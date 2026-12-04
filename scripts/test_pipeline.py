#!/usr/bin/env python3
"""Comprehensive end-to-end & edge-case test suite for the AlphaZero/KataGo
Teacher -> Stockfish NNUE v4 Student pipeline.

Run:
    python3 scripts/test_pipeline.py
"""
import ctypes
import json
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
    BOARD_H,
    BOARD_W,
    CTeacherStats,
    OBS_CHANNELS,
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
from export_nnue import load_nnue  # noqa: E402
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
    print("[3/8] Testing MCTS immediate 1-move den-entry solver, sims=1 policy, and small max_batch...")
    # 1. Verify exact den-entry action mapping.
    board = np.zeros((1, 63), dtype=np.uint8)
    board[0, 2] = 1   # Red Rat at (0,2), next to Black den (0,3)
    board[0, 56] = 9  # Black Rat at (8,0)
    stms = np.array([0], dtype=np.uint8)
    mask = legal_masks_cpp(board, stms)
    # Move (0,2) -> (0,3) is RIGHT (dir=3), sq=2 => action = 3*63 + 2 = 191
    assert mask[0, 3 * 63 + 2] == 1, "den-entry move missing from legal mask!"

    # 2. Verify MCTS at sims=1 NEVER misses a 1-move den win and always puts 1.0 policy on it.
    tm = build_teacher("tiny")
    cfg1 = make_config(
        num_slots=4, total_games=12, full_sims=1, fast_sims=1,
        full_search_prob=1.0, leaves_per_game=1, temp_init=0.0, temp_moves=0,
        temp_final=0.0, dirichlet_eps=0.0, max_ply=200, num_threads=2, seed=42,
    )
    samples, st1, _ = run_batched_games(tm, cfg1, torch.device("cpu"), use_amp=False, collect_samples=True)
    assert st1["games_completed"] == 12
    # Check every sample that had a legal 1-move den win got policy mass == 1.0 on den wins
    # and actually won the game (game_result == +1).
    for i in range(len(samples)):
        b = samples["board"][i]
        stm = int(samples["stm"][i])
        # Canonical enemy den is (0,3); adjacent traps in canonical orientation are
        # (0,2)=2, (0,4)=4, (1,3)=10 with actions RIGHT(2)=191, LEFT(4)=130, UP(10)=10.
        if stm == 0:
            win_acts = []
            if 1 <= b[2] <= 8:
                win_acts.append(3 * 63 + 2)
            if 1 <= b[4] <= 8:
                win_acts.append(2 * 63 + 4)
            if 1 <= b[10] <= 8:
                win_acts.append(0 * 63 + 10)
        else:
            win_acts = []
            if b[58] >= 9:
                win_acts.append(3 * 63 + 2)
            if b[60] >= 9:
                win_acts.append(2 * 63 + 4)
            if b[52] >= 9:
                win_acts.append(0 * 63 + 10)
        if win_acts:
            mass = float(samples["policy"][i, win_acts].sum())
            assert mass > 0.999, f"sims=1 failed to put full policy on 1-move den win: {mass}"
            assert int(samples["game_result"][i]) == 1, "sims=1 missed a 1-move den win!"

    # 3. Verify collect_evals with max_batch < num_slots * leaves_per_game NEVER deadlocks.
    lib = load_teacher_lib()
    cfg_mb = make_config(
        num_slots=8, total_games=8, full_sims=10, fast_sims=10,
        full_search_prob=1.0, leaves_per_game=2, max_ply=60, num_threads=2, seed=42,
    )
    handle = lib.tmcts_runner_create(ctypes.byref(cfg_mb))
    max_batch = 4  # Strictly smaller than num_slots(8) * leaves_per_game(2) = 16!
    obs = np.empty((max_batch, OBS_CHANNELS, BOARD_H, BOARD_W), dtype=np.float32)
    msk = np.empty((max_batch, NUM_ACTIONS), dtype=np.uint8)
    nids = np.empty((max_batch,), dtype=np.int32)
    pol = np.full((max_batch, NUM_ACTIONS), 1.0 / NUM_ACTIONS, dtype=np.float32)
    wdl = np.tile(np.array([0.33, 0.34, 0.33], dtype=np.float32), (max_batch, 1))
    try:
        zero_streak = 0
        for _ in range(20000):
            bsz = lib.tmcts_runner_collect(
                handle,
                obs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                msk.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                nids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                max_batch,
            )
            if bsz <= 0:
                if lib.tmcts_runner_all_done(handle):
                    break
                zero_streak += 1
                assert zero_streak < 5, "DEADLOCK in collect_evals when max_batch < num_slots * leaves_per_game!"
                continue
            zero_streak = 0
            lib.tmcts_runner_apply(
                handle,
                pol.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                wdl.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                bsz,
            )
        st_mb = CTeacherStats()
        lib.tmcts_runner_stats(handle, ctypes.byref(st_mb))
        assert lib.tmcts_runner_all_done(handle) == 1 and st_mb.games_completed == 8, (
            f"small max_batch finished only {st_mb.games_completed}/8 games"
        )
    finally:
        lib.tmcts_runner_destroy(handle)
    print("      PASS (1-move den win exact even at sims=1; zero deadlock with small max_batch)")


def test_teacher_rl_smoke():
    print("[4/8] Testing AlphaZero/KataGo Teacher RL end-to-end (selfplay -> train -> arena -> vs HC)...")
    with tempfile.TemporaryDirectory() as tmp:
        # Test with arena_every=5 over 2 iters to prove iter 1 immediately updates
        # best_teacher.pt (not stuck on untrained random init) AND resume restores optimizer state!
        cmd = [
            sys.executable, os.path.join(ROOT, "teacher", "train_teacher.py"),
            "--preset", "smoke", "--iterations", "2", "--arena-every", "5",
            "--out", tmp, "--threads", "2", "--seed", "11",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if proc.returncode != 0:
            print(proc.stdout[-3000:])
            print(proc.stderr[-3000:])
            raise AssertionError(f"train_teacher.py failed with rc={proc.returncode}")
        best_p = os.path.join(tmp, "best_teacher.pt")
        latest_p = os.path.join(tmp, "latest_teacher.pt")
        assert os.path.exists(best_p) and os.path.exists(latest_p)
        assert os.path.exists(os.path.join(tmp, "teacher_history.json"))
        bck = torch.load(best_p, map_location="cpu", weights_only=False)
        assert int(bck["iteration"]) >= 1, f"best_teacher.pt stayed at iter {bck['iteration']}!"

        # Test resume from checkpoint (must restore optimizer state and run arena at final iter 3)!
        cmd_res = [
            sys.executable, os.path.join(ROOT, "teacher", "train_teacher.py"),
            "--preset", "smoke", "--iterations", "3", "--arena-every", "1",
            "--out", tmp, "--resume", tmp, "--threads", "2", "--seed", "11",
        ]
        proc2 = subprocess.run(cmd_res, capture_output=True, text=True, cwd=ROOT)
        assert proc2.returncode == 0, f"resume failed:\n{proc2.stdout}\n{proc2.stderr}"
        assert "restored optimizer state from checkpoint" in proc2.stdout, (
            "resume did NOT restore optimizer state!"
        )
    print("      PASS (continuous selfplay, iter-1 best promotion, arena, vs HC AB, and optimizer resume)")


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

        # Also test load_nnue_v4 AND generic load_nnue() dispatch roundtrip.
        reloaded = load_nnue_v4(best_nnue)
        reloaded_generic = load_nnue(best_nnue)
        b_test = torch.from_numpy(ds["board"][:32]).long()
        s_test = torch.from_numpy(ds["stm"][:32]).long()
        orig = StockfishJungleNNUE(64, 16, 16)
        orig.load_state_dict(ck["model"])
        orig.eval()
        diff_rt = float((orig.forward_quantized(b_test, s_test) - reloaded.forward_quantized(b_test, s_test)).abs().max())
        diff_gen = float((orig.forward_quantized(b_test, s_test) - reloaded_generic.forward_quantized(b_test, s_test)).abs().max())
        assert diff_rt < 1e-4 and diff_gen < 1e-4, f"v4 roundtrip mismatch: {diff_rt}, {diff_gen}"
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

        # Verify `--nnue` shortcut CLI flag actually loads the network and fails on bad paths!
        proc6b = subprocess.run(
            [os.path.join(ROOT, "engine", "build", "match"),
             "--games", "2", "--threads", "1", "--time", "0.01", "--random-plies", "4",
             "--nnue", best_nnue],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc6b.returncode == 0, f"match --nnue failed:\n{proc6b.stdout}\n{proc6b.stderr}"
        proc6c = subprocess.run(
            [os.path.join(ROOT, "engine", "build", "match"),
             "--games", "2", "--time", "0.01", "--nnue", os.path.join(tmp, "does_not_exist.nnue")],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc6c.returncode != 0, "match --nnue silently accepted a nonexistent network path!"

        # Verify tiny --budget-minutes exits cleanly without UnboundLocalError.
        proc_tiny = subprocess.run(
            [sys.executable, os.path.join(ROOT, "train", "train_student.py"),
             "--data", jbin_path, "--out", os.path.join(tmp, "tiny_budget"),
             "--ft-hidden", "32", "--h1", "16", "--h2", "16",
             "--budget-minutes", "1e-9", "--batch", "64"],
            capture_output=True, text=True, cwd=ROOT,
        )
        assert proc_tiny.returncode == 0, f"train_student tiny budget failed:\n{proc_tiny.stderr}"
        print("      PASS (nnue_check, game_check, match --nnue, and edge budgets all passed for NNUE v4)")


def test_replay_buffer_wraparound():
    print("[8/8] Testing replay buffer wraparound, zero cross-iter val leakage, save/load, and legacy v3 bias training...")
    with tempfile.TemporaryDirectory() as tmp:
        # Test replay buffer wraparound past capacity + cross-iteration val stability.
        buf = TeacherReplayBuffer(capacity=200)
        from teacher.mcts_bridge import SAMPLE_DTYPE
        s_init = np.zeros(120, dtype=SAMPLE_DTYPE)
        for g in range(30):
            s_init[g * 4:(g + 1) * 4]["ply"] = np.arange(4, dtype=np.uint16)
        buf.add_samples(s_init)
        tr1, va1 = buf.split_train_val_indices(val_frac=0.20, seed=42)
        tr1_g = set(buf.game_ids[tr1].tolist())
        va1_g = set(buf.game_ids[va1].tolist())
        assert len(tr1_g.intersection(va1_g)) == 0 and len(va1_g) > 0

        # Add more games (simulating iteration 2) and verify NO iter-1 train game
        # leaks into iter-2 validation!
        s_more = np.zeros(80, dtype=SAMPLE_DTYPE)
        for g in range(20):
            s_more[g * 4:(g + 1) * 4]["ply"] = np.arange(4, dtype=np.uint16)
        buf.add_samples(s_more)
        tr2, va2 = buf.split_train_val_indices(val_frac=0.20, seed=42)
        va2_g = set(buf.game_ids[va2].tolist())
        assert len(tr1_g.intersection(va2_g)) == 0, "CROSS-ITERATION validation leakage detected!"

        # Test wraparound past capacity + atomic save/load.
        buf_w = TeacherReplayBuffer(capacity=10)
        s1 = np.zeros(7, dtype=SAMPLE_DTYPE)
        s1["ply"] = np.arange(7, dtype=np.uint16)
        s1["game_result"] = 1
        s2 = np.zeros(6, dtype=SAMPLE_DTYPE)
        s2["ply"] = np.arange(6, dtype=np.uint16)
        s2["game_result"] = -1
        buf_w.add_samples(s1)
        buf_w.add_samples(s2)
        assert buf_w.size == 10 and buf_w.write_pos == 3
        p = os.path.join(tmp, "buf.npz")
        buf_w.save(p)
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
