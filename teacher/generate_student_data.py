#!/usr/bin/env python3
"""Generate Stockfish-grade Student NNUE training shards using a trained Teacher model.

Uses the C++ Batched MCTS engine + A100 GPU Teacher SE-ResNet to play diverse
self-play games (with random opening plies and occasional random exploration
moves, just like Stockfish's `gensfen`) and writes compact 72-byte `.jbin`
records containing:

    board[63]   uint8   (0 empty, 1..8 Red, 9..16 Black)
    stm         uint8   (0 Red, 1 Black)
    result      int8    (-1 loss, 0 draw, +1 win from stm view)
    flags       uint8   (bit0=is_tactical, bit1=is_random_move, bit2=full_search)
    ply         uint16  (ply in game)
    wdl_win     uint8   (Teacher MCTS P_win quantized to 0..255)
    wdl_draw    uint8   (Teacher MCTS P_draw quantized to 0..255)
    teacher_q   int16   (Teacher MCTS Q in [-1,1] quantized by * 10000)

Example (Colab A100 40GB):
    python3 teacher/generate_student_data.py \
        --teacher runs/teacher/best_teacher.pt \
        --out data/student_shards/shard_00.jbin \
        --games 10000 --sims 250 --num-slots 256
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from teacher.mcts_bridge import make_config, run_batched_games  # noqa: E402
from teacher.model import load_teacher_checkpoint  # noqa: E402

# 72-byte little-endian Student distillation record format (.jbin).
JBIN_DTYPE = np.dtype([
    ("board", np.uint8, (63,)),
    ("stm", np.uint8),
    ("result", np.int8),
    ("flags", np.uint8),
    ("ply", "<u2"),
    ("wdl_win", np.uint8),
    ("wdl_draw", np.uint8),
    ("teacher_q", "<i2"),
])
assert JBIN_DTYPE.itemsize == 72


def pack_samples_to_jbin(samples: np.ndarray) -> np.ndarray:
    """Convert CTeacherSample array into compact 72-byte JBIN_DTYPE records."""
    n = len(samples)
    out = np.empty(n, dtype=JBIN_DTYPE)
    out["board"] = samples["board"]
    out["stm"] = samples["stm"]
    out["result"] = samples["game_result"]
    # Remap flags: CTeacherSample bit0=full_search, bit1=is_tactical, bit2=is_random_move
    # -> JBIN: bit0=is_tactical, bit1=is_random_move, bit2=full_search
    sf = samples["flags"]
    is_tac = ((sf >> 1) & 1).astype(np.uint8)
    is_rnd = ((sf >> 2) & 1).astype(np.uint8)
    is_full = (sf & 1).astype(np.uint8)
    out["flags"] = (is_tac | (is_rnd << 1) | (is_full << 2)).astype(np.uint8)
    out["ply"] = samples["ply"]

    wdl = np.clip(samples["root_wdl"], 0.0, 1.0)
    out["wdl_win"] = np.rint(wdl[:, 0] * 255.0).astype(np.uint8)
    out["wdl_draw"] = np.rint(wdl[:, 1] * 255.0).astype(np.uint8)
    q = np.clip(samples["root_q"], -1.0, 1.0)
    out["teacher_q"] = np.rint(q * 10000.0).astype("<i2")
    return out


def get_device():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description="Generate Stockfish NNUE student data from trained Teacher")
    ap.add_argument("--teacher", required=True, help="path to trained best_teacher.pt")
    ap.add_argument("--out", required=True, help="output .jbin shard path")
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--num-slots", type=int, default=256)
    ap.add_argument("--leaves-per-game", type=int, default=2)
    ap.add_argument("--random-plies", type=int, default=6,
                    help="random opening plies for wide board diversity")
    ap.add_argument("--random-move-prob", type=float, default=0.04,
                    help="occasional random exploration move (flagged for filtering)")
    ap.add_argument("--temp-init", type=float, default=0.8)
    ap.add_argument("--temp-moves", type=int, default=16)
    ap.add_argument("--temp-final", type=float, default=0.1)
    ap.add_argument("--dirichlet-eps", type=float, default=0.15)
    ap.add_argument("--max-ply", type=int, default=200)
    ap.add_argument("--resign", action="store_true")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=424242)
    args = ap.parse_args()

    if args.games <= 0:
        print("ERROR: --games must be > 0", file=sys.stderr)
        return 2

    device = get_device()
    use_amp = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    model, ck = load_teacher_checkpoint(args.teacher, device=device)
    print(f"loaded teacher {args.teacher} (iter {ck.get('iteration', '?')}) on {device}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cfg = make_config(
        num_slots=min(args.num_slots, args.games),
        total_games=args.games,
        full_sims=args.sims,
        fast_sims=args.sims,
        full_search_prob=1.0,
        leaves_per_game=args.leaves_per_game,
        dirichlet_alpha=0.30,
        dirichlet_eps=args.dirichlet_eps,
        temp_init=args.temp_init,
        temp_moves=args.temp_moves,
        temp_final=args.temp_final,
        random_plies=args.random_plies,
        random_move_prob=args.random_move_prob,
        max_ply=args.max_ply,
        resign_enabled=1 if args.resign else 0,
        resign_threshold=-0.95,
        mode=0,
        num_threads=args.threads,
        seed=args.seed,
    )

    total_written = 0
    quiet_count = 0
    sum_q = sum_qq = sum_r = sum_rr = sum_qr = 0.0

    tmp_path = args.out + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            def on_chunk(chunk: np.ndarray):
                nonlocal total_written, quiet_count, sum_q, sum_qq, sum_r, sum_rr, sum_qr
                packed = pack_samples_to_jbin(chunk)
                f.write(packed.tobytes())
                total_written += len(packed)
                quiet_count += int(((packed["flags"] & 3) == 0).sum())
                q = packed["teacher_q"].astype(np.float64) / 10000.0
                r = packed["result"].astype(np.float64)
                sum_q += float(q.sum())
                sum_qq += float((q * q).sum())
                sum_r += float(r.sum())
                sum_rr += float((r * r).sum())
                sum_qr += float((q * r).sum())

            _, stats, elapsed = run_batched_games(
                model, cfg, device, use_amp=use_amp,
                collect_samples=True, on_samples=on_chunk,
            )
            if total_written == 0:
                raise RuntimeError("no positions generated; refusing to write empty .jbin shard")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, args.out)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    corr = 0.0
    if total_written > 2:
        cov = sum_qr - sum_q * sum_r / total_written
        vq = sum_qq - sum_q * sum_q / total_written
        vr = sum_rr - sum_r * sum_r / total_written
        if vq > 0 and vr > 0:
            corr = cov / ((vq * vr) ** 0.5)

    summary = {
        "out": args.out,
        "bytes": os.path.getsize(args.out),
        "games": stats["games_completed"],
        "positions": total_written,
        "quiet_positions": quiet_count,
        "quiet_frac": round(quiet_count / max(1, total_written), 4),
        "red_wins": stats["a_wins"],
        "black_wins": stats["b_wins"],
        "draws": stats["draws"],
        "corr_teacher_outcome": round(corr, 4),
        "seconds": round(elapsed, 2),
        "positions_per_second": round(total_written / max(elapsed, 1e-6), 1),
        "evals_per_second": round(stats["total_evals"] / max(elapsed, 1e-6), 1),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
