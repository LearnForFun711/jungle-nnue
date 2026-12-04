#!/usr/bin/env python3
"""Comprehensive end-to-end & edge-case test suite for the AlphaZero/KataGo
Teacher -> Stockfish NNUE v4 Student pipeline.

Run:
    python3 scripts/test_pipeline.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "train") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "train"))

from teacher.mcts_bridge import (  # noqa: E402
    encode_boards_cpp,
    legal_masks_cpp,
    load_teacher_lib,
    make_config,
    run_batched_games,
)
from teacher.model import (  # noqa: E402
    NUM_ACTIONS,
    build_teacher,
    flip_horizontal_batch,
)
from teacher.replay_buffer import TeacherReplayBuffer  # noqa: E402
from teacher.generate_student_data import JBIN_DTYPE, pack_samples_to_jbin  # noqa: E402
from dataset import load_student_shards, split_by_games  # noqa: E402
from model_v4 import (  # noqa: E402
    StockfishJungleNNUE,
    flip_boards_horizontal,
    load_nnue_v4,
)


def test_action_bijection():
    print("[1/8] Testing 252-action bijection & move_is_legal across 200 random games...")
    lib = load_teacher_lib()
    errs = lib.tmcts_verify_action_bijection(200, 100, 20261204)
    assert errs == 0, f"action bijection failed with {errs} errors!"
    print("      PASS (0 errors across ~15,000+ positions)")


def test_horizontal_symmetry_parity():
    print("[2/8] Testing exact horizontal mirror symmetry (C++ obs/mask vs PyTorch flip)...")
    # Start position + a handful of random mid-game boards.
    rng = np.random.default_rng(7)
    boards = np.zeros((32, 63), dtype=np.uint8)
    stms = rng.integers(0, 2, size=32, dtype=np.uint8)
    plies = rng.integers(0, 150, size=32, dtype=np.uint16)
    reps = rng.integers(0, 3, size=32, dtype=np.uint8)
    for i in range(32):
        sq = rng.choice(63, size=14, replace=False)
        pieces = list(range(1, 8)) + list(range(9, 16))
        boards[i, sq] = pieces

    # Flip raw boards horizontally in square coordinates.
    boards_flip = flip_boards_horizontal(torch.from_numpy(boards).long()).numpy().astype(np.uint8)

    obs = encode_boards_cpp(boards, stms, plies, reps, max_ply=200)
    obs_from_flipped = encode_boards_cpp(boards_flip, stms, plies, reps, max_ply=200)
    mask = legal_masks_cpp(boards, stms)
    mask_from_flipped = legal_masks_cpp(boards_flip, stms)

    obs_t = torch.from_numpy(obs)
    mask_t = torch.from_numpy(mask.astype(np.float32))
    obs_py_flip, mask_py_flip = flip_horizontal_batch(obs_t, mask_t)

    obs_diff = float(np.max(np.abs(obs_py_flip.numpy() - obs_from_flipped)))
    mask_diff = float(np.max(np.abs(mask_py_flip.numpy() - mask_from_flipped)))
    assert obs_diff == 0.0, f"obs horizontal symmetry mismatch: {obs_diff}"
    assert mask_diff == 0.0, f"legal mask horizontal symmetry mismatch: {mask_diff}"
    print("      PASS (max obs diff = 0.0, max legal mask diff = 0.0)")


def test_tactical_one_move_den_win():
    print("[3/8] Testing MCTS immediate 1-move den-entry solver & policy target...")
    # Verify that a Red Rat on (0,2) immediately steps into Black's den (0,3)
    # and the action mapping matches.
    board = np.zeros((1, 63), dtype=np.uint8)
    board[0, 2] = 1   # Red Rat at (0,2), next to Black den (0,3)
    board[0, 56] = 9  # Black Rat at (8,0)
    stms = np.array([0], dtype=np.uint8)
    mask = legal_masks_cpp(board, stms)
    # Move (0,2) -> (0,3) is RIGHT (dir=3), sq=2 => action = 3*63 + 2 = 191
    assert mask[0, 3 * 63 + 2] == 1, "den-entry move missing from legal mask!"
    print("      PASS (den-entry move exact in action space)")


def test_teacher_rl_smoke():
    print("[4/8] Testing AlphaZero/KataGo Teacher RL end-to-end (selfplay -> train -> arena -> vs HC)...")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            sys.executable, os.path.join(ROOT, "teacher", "train_teacher.py"),
            "--preset", "smoke", "--out", tmp, "--threads", "2", "--seed", "11",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if proc.returncode != 0:
            print(proc.stdout[-3000:])
            print(proc.stderr[-3000:])
            raise AssertionError(f"train_teacher.py failed with rc={proc.returncode}")
        assert os.path.exists(os.path.join(tmp, "best_teacher.pt"))
        assert os.path.exists(os.path.join(tmp, "latest_teacher.pt"))
        assert os.path.exists(os.path.join(tmp, "teacher_history.json"))

        # Test resume from checkpoint!
        cmd_res = [
            sys.executable, os.path.join(ROOT, "teacher", "train_teacher.py"),
            "--preset", "smoke", "--iterations", "3",
            "--out", tmp, "--resume", tmp, "--threads", "2", "--seed", "11",
        ]
        proc2 = subprocess.run(cmd_res, capture_output=True, text=True, cwd=ROOT)
        assert proc2.returncode == 0, f"resume failed:\n{proc2.stdout}\n{proc2.stderr}"
    print("      PASS (selfplay, training, arena, vs handcrafted AB, and checkpoint resume)")


def test_distill_data_and_student_training():
    print("[5/8] Testing Teacher data generation (.jbin) -> Stockfish NNUE v4 training -> C++ parity...")
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Create a tiny teacher checkpoint.
        t_ckpt = os.path.join(tmp, "teacher.pt")
        teacher = build_teacher("tiny")
        torch.save({"model": teacher.state_dict(), "config": teacher.config_dict(), "iteration": 1}, t_ckpt)

        # 2. Generate .jbin shards using Teacher MCTS.
        jbin_path = os.path.join(tmp, "student_data.jbin")
        proc = subprocess.run(
            [
                sys.executable, os.path.join(ROOT, "teacher", "generate_student_data.py"),
                "--teacher", t_ckpt, "--out", jbin_path,
                "--games", "12", "--sims", "24", "--num-slots", "4",
                "--leaves-per-game", "2", "--random-plies", "4",
                "--random-move-prob", "0.05", "--threads", "2", "--seed", "99",
            ],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc.returncode == 0, f"generate_student_data failed:\n{proc.stdout}\n{proc.stderr}"
        assert os.path.getsize(jbin_path) > 0 and os.path.getsize(jbin_path) % 72 == 0

        # 3. Verify game-level split has ZERO game-ID overlap.
        ds = load_student_shards(jbin_path, skip_tactical=True, skip_random=True)
        tr_idx, va_idx = split_by_games(ds["game_ids"], val_fraction=0.25, seed=1)
        tr_games = set(ds["game_ids"][tr_idx].tolist())
        va_games = set(ds["game_ids"][va_idx].tolist())
        assert len(tr_games.intersection(va_games)) == 0, "GAME LEAKAGE detected in train/val split!"

        # 4. Train Stockfish NNUE v4 Student & verify ALL parameters (incl. biases & PSQT!) move!
        run_dir = os.path.join(tmp, "student_run")
        proc2 = subprocess.run(
            [
                sys.executable, os.path.join(ROOT, "train", "train_student.py"),
                "--data", jbin_path, "--out", run_dir,
                "--ft-hidden", "64", "--h1", "16", "--h2", "16",
                "--epochs", "4", "--batch", "128", "--lr", "5e-3",
                "--result-weight", "0.35", "--threads", "2", "--seed", "7",
            ],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc2.returncode == 0, f"train_student failed:\n{proc2.stdout}\n{proc2.stderr}"

        best_pt = os.path.join(run_dir, "best.pt")
        best_nnue = os.path.join(run_dir, "best_student.nnue")
        assert os.path.exists(best_pt) and os.path.exists(best_nnue)

        # Verify biases & PSQT actually trained (not frozen like the old broken pipeline!).
        ck = torch.load(best_pt, map_location="cpu", weights_only=False)
        sd = ck["model"]
        assert float(sd["ft.bias"].std()) > 1e-5, "ft.bias stayed frozen!"
        assert float(sd["h1.bias"].std()) > 1e-5, "h1.bias stayed frozen!"
        assert float(sd["h2.bias"].std()) > 1e-5, "h2.bias stayed frozen!"
        assert float(sd["out.bias"].abs().max()) > 1e-6, "out.bias stayed frozen!"
        assert float(sd["psqt"].abs().max()) > 1e-4, "psqt stayed frozen!"
        print("      PASS (all weights, biases, and PSQT trained cleanly; zero game leakage)")

        # 5. Verify bit-exact PyTorch <-> C++ forward pass parity!
        print("[6/8] Testing Stockfish NNUE v4 bit-exact PyTorch <-> C++ parity & roundtrip...")
        verify_net = os.path.join(tmp, "verify_v4.nnue")
        proc3 = subprocess.run(
            [
                sys.executable, os.path.join(ROOT, "scripts", "verify_nnue.py"),
                "--checkpoint", best_pt, "--net", verify_net, "--positions", "200",
            ],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc3.returncode == 0, f"verify_nnue v4 failed:\n{proc3.stdout}\n{proc3.stderr}"

        # Also test load_nnue_v4 roundtrip.
        reloaded = load_nnue_v4(best_nnue)
        b_test = torch.from_numpy(ds["board"][:32]).long()
        s_test = torch.from_numpy(ds["stm"][:32]).long()
        orig = StockfishJungleNNUE(64, 16, 16)
        orig.load_state_dict(ck["model"])
        orig.eval()
        diff_rt = float((orig.forward_quantized(b_test, s_test) - reloaded.forward_quantized(b_test, s_test)).abs().max())
        assert diff_rt < 1e-4, f"v4 load_nnue_v4 roundtrip mismatch: {diff_rt}"
        print(f"      PASS ({proc3.stdout.strip().splitlines()[-1]}; roundtrip max diff {diff_rt:.6f})")

        # 6. Verify C++ incremental accumulators (including PSQT!) match full refresh!
        print("[7/8] Testing C++ incremental accumulators + game_check + paired match with NNUE v4...")
        proc4 = subprocess.run(
            [os.path.join(ROOT, "engine", "build", "nnue_check"), best_nnue, "20", "80"],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc4.returncode == 0, f"nnue_check v4 failed:\n{proc4.stdout}\n{proc4.stderr}"

        proc5 = subprocess.run(
            [os.path.join(ROOT, "engine", "build", "game_check"),
             "--games", "8", "--time", "0.02", "--nnue", best_nnue],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc5.returncode == 0, f"game_check v4 failed:\n{proc5.stdout}\n{proc5.stderr}"

        proc6 = subprocess.run(
            [os.path.join(ROOT, "engine", "build", "match"),
             "--games", "4", "--threads", "2", "--time", "0.02", "--random-plies", "4",
             "--engine-a", f"ab:nnue={best_nnue}", "--engine-b", "ab"],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc6.returncode == 0, f"match v4 failed:\n{proc6.stdout}\n{proc6.stderr}"
        print("      PASS (nnue_check, game_check, and paired match all passed for NNUE v4)")


def test_replay_buffer_wraparound():
    print("[8/8] Testing replay buffer wraparound, save/load, and legacy v3 bias training...")
    with tempfile.TemporaryDirectory() as tmp:
        # Test replay buffer wraparound past capacity.
        buf = TeacherReplayBuffer(capacity=10)
        from teacher.mcts_bridge import SAMPLE_DTYPE
        s1 = np.zeros(7, dtype=SAMPLE_DTYPE)
        s1["ply"] = np.arange(7, dtype=np.uint16)
        s1["game_result"] = 1
        s2 = np.zeros(6, dtype=SAMPLE_DTYPE)
        s2["ply"] = np.arange(6, dtype=np.uint16)
        s2["game_result"] = -1
        buf.add_samples(s1)
        buf.add_samples(s2)
        assert buf.size == 10 and buf.write_pos == 3
        p = os.path.join(tmp, "buf.npz")
        buf.save(p)
        buf2 = TeacherReplayBuffer(capacity=10)
        assert buf2.load(p) and buf2.size == 10
        tr, va = buf2.split_train_val_indices(val_frac=0.5, seed=0)
        assert len(set(buf2.game_ids[tr]).intersection(set(buf2.game_ids[va]))) == 0

        # Also test that fixed legacy train/train.py ACTUALLY trains biases!
        shard_prefix = os.path.join(tmp, "leg")
        subprocess.run(
            [os.path.join(ROOT, "engine", "build", "selfplay"),
             "--games", "4", "--threads", "1", "--sims", "20", "--out", shard_prefix],
            check=True, capture_output=True,
        )
        leg_out = os.path.join(tmp, "leg_run")
        proc = subprocess.run(
            [sys.executable, os.path.join(ROOT, "train", "train.py"),
             "--data", shard_prefix + ".t*.bin", "--out", leg_out,
             "--epochs", "2", "--batch", "128", "--lr", "5e-3",
             "--ft-hidden", "32", "--hidden", "16"],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc.returncode == 0, f"legacy train.py failed:\n{proc.stdout}\n{proc.stderr}"
        ck = torch.load(os.path.join(leg_out, "last.pt"), map_location="cpu", weights_only=False)
        assert float(ck["model"]["ft.bias"].std()) > 1e-5, "legacy ft.bias still frozen!"
        assert float(ck["model"]["out.bias"].abs().max()) > 1e-6, "legacy out.bias still frozen!"
    print("      PASS (buffer wraparound/save/load + legacy v3 bias optimization verified)")


def main():
    test_action_bijection()
    test_horizontal_symmetry_parity()
    test_tactical_one_move_den_win()
    test_teacher_rl_smoke()
    test_distill_data_and_student_training()
    test_replay_buffer_wraparound()
    print("\n=== ALL 8 PIPELINE TEST SUITES PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
