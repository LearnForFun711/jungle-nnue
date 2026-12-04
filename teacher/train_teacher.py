#!/usr/bin/env python3
"""AlphaZero/KataGo-style MCTS + Reinforcement Learning Teacher Training Loop.

Optimized for Google Colab A100 (40GB VRAM), while also running seamlessly on
Apple Silicon MPS or CPU for local testing.

Example (Colab A100 40GB):
    python3 teacher/train_teacher.py --preset a100-strong --out runs/teacher_a100

Example (fast local smoke test):
    python3 teacher/train_teacher.py --preset smoke --out runs/teacher_smoke
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from teacher.mcts_bridge import (  # noqa: E402
    encode_boards_cpp,
    legal_masks_cpp,
    make_config,
    run_batched_games,
)
from teacher.model import (  # noqa: E402
    JungleTeacherNet,
    build_teacher,
    flip_horizontal_batch,
    load_teacher_checkpoint,
)
from teacher.replay_buffer import TeacherReplayBuffer  # noqa: E402


RUN_PRESETS = {
    "smoke": dict(
        model_preset="tiny",
        iterations=2,
        games_per_iter=8,
        num_slots=8,
        leaves_per_game=4,
        full_sims=20,
        fast_sims=12,
        full_search_prob=0.50,
        buffer_capacity=20_000,
        train_steps=10,
        batch_size=64,
        lr=1.5e-3,
        arena_every=1,
        arena_games=4,
        arena_sims=16,
        bench_hc_every=1,
        bench_hc_games=4,
        bench_hc_sims=16,
        bench_hc_ab_time=0.01,
        resign_start_iter=999,
    ),
    "a100-fast": dict(
        model_preset="small",
        iterations=25,
        games_per_iter=256,
        num_slots=128,
        leaves_per_game=4,
        full_sims=300,
        fast_sims=64,
        full_search_prob=0.25,
        buffer_capacity=600_000,
        train_steps=200,
        batch_size=1024,
        lr=1.5e-3,
        arena_every=5,
        arena_games=32,
        arena_sims=160,
        bench_hc_every=5,
        bench_hc_games=20,
        bench_hc_sims=200,
        bench_hc_ab_time=0.05,
        resign_start_iter=6,
    ),
    "a100-strong": dict(
        model_preset="medium",
        iterations=60,
        games_per_iter=512,
        num_slots=256,
        leaves_per_game=4,
        full_sims=400,
        fast_sims=80,
        full_search_prob=0.25,
        buffer_capacity=1_200_000,
        train_steps=300,
        batch_size=1024,
        lr=1.5e-3,
        arena_every=5,
        arena_games=40,
        arena_sims=200,
        bench_hc_every=5,
        bench_hc_games=24,
        bench_hc_sims=250,
        bench_hc_ab_time=0.05,
        resign_start_iter=6,
    ),
}


def get_device():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def elo_from_score(score: float) -> float:
    if score <= 0.0:
        return -800.0
    if score >= 1.0:
        return 800.0
    return -400.0 * math.log10(1.0 / score - 1.0)


def compute_iter_train_steps(buf_size: int, max_steps: int, batch_size: int,
                             max_epochs_per_iter: float = 2.0) -> int:
    """Cap early-iteration gradient steps based on current replay buffer size.

    Prevents iteration 1 (when the buffer holds only ~20k-50k random-play
    positions) from running 6-10 full epochs over pure random noise, while
    restoring full `max_steps` once the buffer fills and preserving small
    smoke-preset step counts.
    """
    max_steps = max(1, int(max_steps))
    if max_epochs_per_iter <= 0.0:
        return max_steps
    min_steps = min(max_steps, 10)
    cap = int(round(float(max_epochs_per_iter) * float(max(0, buf_size)) / float(max(1, batch_size))))
    return max(1, min(max_steps, max(min_steps, cap)))


def compute_iter_lr(it: int, total_iters: int, base_lr: float,
                    min_lr_frac: float, warmup_iters: int = -1) -> float:
    """Gentle linear warmup over early iterations followed by cosine decay.

    When `warmup_iters < 0` (auto), uses `min(3, max(1, total_iters // 4))`,
    so short smoke runs (`total_iters < 8`) start at `base_lr` while full A100
    runs (`total_iters = 25..60`) warm up smoothly across iterations 1..3.
    """
    total_iters = max(1, int(total_iters))
    if warmup_iters < 0:
        warmup_iters = min(3, max(1, total_iters // 4))
    warmup_iters = max(1, min(int(warmup_iters), total_iters))
    if it < warmup_iters:
        return float(base_lr) * (float(it) / float(warmup_iters))
    prog = (it - warmup_iters) / max(1, total_iters - warmup_iters)
    prog = min(1.0, max(0.0, prog))
    return float(base_lr) * (
        min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))
    )


def _atomic_write_json(path: str, payload: dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w") as f:
            json.dump(payload, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def build_batch_tensors(buf: TeacherReplayBuffer, idx: np.ndarray,
                        max_ply: int, device, augment: bool,
                        rng: np.random.Generator, mcts_wdl_weight: float):
    """Fetch a mini-batch from replay buffer, encode observations in C++, and
    optionally apply exact horizontal mirror symmetry augmentation."""
    boards = buf.boards[idx]
    stms = buf.stms[idx]
    plies = buf.plies[idx]
    reps = buf.reps[idx]

    obs_np = encode_boards_cpp(boards, stms, plies, reps, max_ply=max_ply)
    mask_np = legal_masks_cpp(boards, stms)

    pol_np = buf.policies[idx].astype(np.float32)
    root_wdl_np = buf.root_wdl[idx].astype(np.float32)
    res_np = buf.results[idx]
    aux_np = buf.aux_mat[idx].astype(np.float32)
    pol_mask_np = ((buf.flags[idx] & 1) != 0).astype(np.float32)

    # Convert game result (-1, 0, +1) -> WDL one-hot [win, draw, loss].
    outcome_wdl = np.zeros((len(idx), 3), dtype=np.float32)
    outcome_wdl[res_np > 0, 0] = 1.0
    outcome_wdl[res_np == 0, 1] = 1.0
    outcome_wdl[res_np < 0, 2] = 1.0
    w = float(mcts_wdl_weight)
    wdl_target_np = (1.0 - w) * outcome_wdl + w * root_wdl_np

    obs = torch.from_numpy(obs_np).to(device)
    mask = torch.from_numpy(mask_np).to(device)
    pol_target = torch.from_numpy(pol_np).to(device)
    wdl_target = torch.from_numpy(wdl_target_np).to(device)
    aux_target = torch.from_numpy(aux_np).to(device)
    pol_weight = torch.from_numpy(pol_mask_np).to(device)

    if augment:
        do_flip = torch.from_numpy(rng.random(len(idx)) < 0.5).to(device)
        if bool(do_flip.any()):
            obs_f, pol_f = flip_horizontal_batch(obs[do_flip], pol_target[do_flip])
            _, mask_f = flip_horizontal_batch(
                obs[do_flip], mask[do_flip].float()
            )
            obs[do_flip] = obs_f
            pol_target[do_flip] = pol_f
            mask[do_flip] = (mask_f > 0.5).to(torch.uint8)

    return obs, mask, pol_target, wdl_target, aux_target, pol_weight


def compute_teacher_losses(model: JungleTeacherNet, obs, mask, pol_target,
                           wdl_target, aux_target, pol_weight,
                           use_amp: bool):
    amp_enabled = use_amp and (obs.device.type == "cuda") and torch.cuda.is_bf16_supported()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        pol_logits, wdl_logits, aux_pred = model(obs)

    pol_logits = pol_logits.float()
    wdl_logits = wdl_logits.float()
    aux_pred = aux_pred.float()

    # Masked policy cross-entropy (computed ONLY on full-search moves!).
    masked_logits = pol_logits.masked_fill(mask == 0, -1e9)
    log_p = F.log_softmax(masked_logits, dim=-1)
    ce_pol_per = -(pol_target * log_p).sum(dim=-1)
    pol_denom = pol_weight.sum().clamp_min(1.0)
    pol_loss = (ce_pol_per * pol_weight).sum() / pol_denom

    # WDL cross-entropy.
    log_w = F.log_softmax(wdl_logits, dim=-1)
    wdl_loss = -(wdl_target * log_w).sum(dim=-1).mean()

    # Auxiliary final-game score margin loss (KataGo-style dense signal).
    aux_loss = F.smooth_l1_loss(aux_pred, aux_target)

    total = pol_loss + 1.5 * wdl_loss + 0.25 * aux_loss
    return total, pol_loss, wdl_loss, aux_loss, wdl_logits


def select_val_indices(va_idx: np.ndarray, max_samples: int = 16384) -> np.ndarray:
    """Deterministically cap validation positions across the full sliding window.

    When validation grows past `max_samples`, takes evenly-spaced positions from
    earliest to newest instead of truncating to the oldest buffer prefix.
    """
    if len(va_idx) <= max_samples:
        return va_idx
    return va_idx[np.linspace(0, len(va_idx) - 1, max_samples, dtype=np.int64)]


def train_iteration(model: JungleTeacherNet, opt, buf: TeacherReplayBuffer,
                    steps: int, batch_size: int, max_ply: int,
                    mcts_wdl_weight: float, device, use_amp: bool,
                    seed: int, val_seed: int):
    # Use fixed `val_seed` so game-level validation split is invariant across
    # iterations (zero cross-iteration leakage of previously trained games).
    tr_idx, va_idx = buf.split_train_val_indices(val_frac=0.05, seed=val_seed)
    rng = np.random.default_rng(seed)

    model.train()
    tr_pol_sum = tr_pol_weight = 0.0
    tr_wdl = tr_aux = 0.0
    for _ in range(steps):
        pick = tr_idx[rng.integers(0, len(tr_idx), size=min(batch_size, len(tr_idx)))]
        obs, mask, pol_t, wdl_t, aux_t, pol_w = build_batch_tensors(
            buf, pick, max_ply, device, augment=True, rng=rng,
            mcts_wdl_weight=mcts_wdl_weight,
        )
        total, pol_l, wdl_l, aux_l, _ = compute_teacher_losses(
            model, obs, mask, pol_t, wdl_t, aux_t, pol_w, use_amp=use_amp
        )
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        pw_sum = float(pol_w.sum().item())
        if pw_sum > 0.0:
            tr_pol_sum += float(pol_l.item()) * max(pw_sum, 1.0)
            tr_pol_weight += pw_sum
        tr_wdl += float(wdl_l.item())
        tr_aux += float(aux_l.item())

    # Game-level validation (no leakage). When validation grows past 16,384
    # positions, take a deterministic evenly-spaced subsample across the full
    # sliding window so recent games are always represented alongside older ones.
    eval_va_idx = select_val_indices(va_idx, max_samples=16384)
    model.eval()
    va_pol_sum = va_pol_weight = 0.0
    va_wdl_sum = va_aux_sum = 0.0
    va_samples = 0
    val_preds, val_res = [], []
    with torch.no_grad():
        for i in range(0, len(eval_va_idx), batch_size):
            sub = eval_va_idx[i:i + batch_size]
            if len(sub) == 0:
                continue
            obs, mask, pol_t, wdl_t, aux_t, pol_w = build_batch_tensors(
                buf, sub, max_ply, device, augment=False, rng=rng,
                mcts_wdl_weight=mcts_wdl_weight,
            )
            _, pol_l, wdl_l, aux_l, wdl_logits = compute_teacher_losses(
                model, obs, mask, pol_t, wdl_t, aux_t, pol_w, use_amp=use_amp
            )
            bs = len(sub)
            pw_sum = float(pol_w.sum().item())
            if pw_sum > 0.0:
                va_pol_sum += float(pol_l.item()) * max(pw_sum, 1.0)
                va_pol_weight += pw_sum
            va_wdl_sum += float(wdl_l.item()) * bs
            va_aux_sum += float(aux_l.item()) * bs
            va_samples += bs
            wdl_p = F.softmax(wdl_logits, dim=-1)
            v_pred = (wdl_p[:, 0] - wdl_p[:, 2]).cpu().numpy()
            val_preds.append(v_pred)
            val_res.append(buf.results[sub].astype(np.float32))

    corr = 0.0
    if val_preds:
        vp = np.concatenate(val_preds)
        vr = np.concatenate(val_res)
        if vp.std() > 1e-6 and vr.std() > 1e-6:
            corr = float(np.corrcoef(vp, vr)[0, 1])

    ns = max(1, va_samples)
    return {
        "train_pol_loss": (tr_pol_sum / tr_pol_weight) if tr_pol_weight > 0.0 else 0.0,
        "train_wdl_loss": tr_wdl / max(1, steps),
        "train_aux_loss": tr_aux / max(1, steps),
        "val_pol_loss": (va_pol_sum / va_pol_weight) if va_pol_weight > 0.0 else 0.0,
        "val_wdl_loss": va_wdl_sum / ns,
        "val_aux_loss": va_aux_sum / ns,
        "val_corr_outcome": corr,
    }


def save_checkpoint(path: str, model: JungleTeacherNet, opt, iteration: int,
                    best_elo: float, history: list):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    payload = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict() if opt is not None else None,
        "config": model.config_dict(),
        "iteration": iteration,
        "best_elo": best_elo,
        "history": history,
    }
    try:
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def main():
    ap = argparse.ArgumentParser(description="Train AlphaZero/KataGo Jungle Chess Teacher")
    ap.add_argument("--preset", default="a100-strong", choices=list(RUN_PRESETS.keys()))
    ap.add_argument("--out", default="runs/teacher")
    ap.add_argument("--model-preset", default="")
    ap.add_argument("--channels", type=int, default=0)
    ap.add_argument("--blocks", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=0)
    ap.add_argument("--games-per-iter", type=int, default=0)
    ap.add_argument("--num-slots", type=int, default=0)
    ap.add_argument("--leaves-per-game", type=int, default=0)
    ap.add_argument("--full-sims", type=int, default=0)
    ap.add_argument("--fast-sims", type=int, default=0)
    ap.add_argument("--full-search-prob", type=float, default=-1.0)
    ap.add_argument("--buffer-capacity", type=int, default=0)
    ap.add_argument("--train-steps", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--min-lr-frac", type=float, default=0.10)
    ap.add_argument("--warmup-iters", type=int, default=-1,
                    help="early LR warmup iterations (-1 = auto)")
    ap.add_argument("--max-epochs-per-iter", type=float, default=2.0,
                    help="cap early-iter gradient steps to this many buffer passes (0 disables)")
    ap.add_argument("--mcts-wdl-weight", type=float, default=0.20)
    ap.add_argument("--max-ply", type=int, default=200)
    ap.add_argument("--arena-every", type=int, default=-1)
    ap.add_argument("--arena-games", type=int, default=0)
    ap.add_argument("--arena-sims", type=int, default=0)
    ap.add_argument("--promote-threshold", type=float, default=0.52)
    ap.add_argument("--selfplay-actor", default="latest", choices=("latest", "best"),
                    help="'latest' (AlphaZero/KataGo continuous self-play, recommended) or 'best' (strict arena-gated)")
    ap.add_argument("--bench-hc-every", type=int, default=-1)
    ap.add_argument("--bench-hc-games", type=int, default=0)
    ap.add_argument("--bench-hc-sims", type=int, default=0)
    ap.add_argument("--bench-hc-ab-time", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--resume", default="", help="resume from checkpoint or output dir")
    ap.add_argument("--save-buffer", action="store_true",
                    help="persist replay buffer to disk every 5 iters for Colab resume")
    args = ap.parse_args()

    cfg = dict(RUN_PRESETS[args.preset])
    if args.model_preset:
        cfg["model_preset"] = args.model_preset
    for k_arg, k_cfg in [
        ("iterations", "iterations"),
        ("games_per_iter", "games_per_iter"),
        ("num_slots", "num_slots"),
        ("leaves_per_game", "leaves_per_game"),
        ("full_sims", "full_sims"),
        ("fast_sims", "fast_sims"),
        ("buffer_capacity", "buffer_capacity"),
        ("train_steps", "train_steps"),
        ("batch_size", "batch_size"),
        ("arena_games", "arena_games"),
        ("arena_sims", "arena_sims"),
        ("bench_hc_games", "bench_hc_games"),
        ("bench_hc_sims", "bench_hc_sims"),
    ]:
        val = getattr(args, k_arg)
        if val > 0:
            cfg[k_cfg] = val
    if args.full_search_prob >= 0.0:
        cfg["full_search_prob"] = args.full_search_prob
    if args.lr > 0.0:
        cfg["lr"] = args.lr
    if args.arena_every >= 0:
        cfg["arena_every"] = args.arena_every
    if args.bench_hc_every >= 0:
        cfg["bench_hc_every"] = args.bench_hc_every
    if args.bench_hc_ab_time > 0.0:
        cfg["bench_hc_ab_time"] = args.bench_hc_ab_time

    os.makedirs(args.out, exist_ok=True)
    device = get_device()
    use_amp = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"=== AlphaZero/KataGo Jungle Chess Teacher RL ===")
    print(f"  device         : {device} (amp={use_amp})")
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"  gpu            : {p.name} ({p.total_memory / 1e9:.1f} GB VRAM)")
    print(f"  preset         : {args.preset} -> {cfg}")

    best_path = os.path.join(args.out, "best_teacher.pt")
    latest_path = os.path.join(args.out, "latest_teacher.pt")
    buf_path = os.path.join(args.out, "replay_buffer.npz")
    hist_path = os.path.join(args.out, "teacher_history.json")

    start_iter = 0
    best_iter = 0
    best_elo = 0.0
    history = []
    resumed_opt_state = None

    resume_ckpt = args.resume
    if resume_ckpt and os.path.isdir(resume_ckpt):
        cand = os.path.join(resume_ckpt, "latest_teacher.pt")
        resume_ckpt = cand if os.path.exists(cand) else ""

    if resume_ckpt and os.path.exists(resume_ckpt):
        model, ck = load_teacher_checkpoint(resume_ckpt, device=device)
        best_model = copy.deepcopy(model)
        best_iter = int(ck.get("iteration", 0))
        if os.path.exists(best_path):
            best_model, bck = load_teacher_checkpoint(best_path, device=device)
            best_iter = int(bck.get("iteration", best_iter))
        start_iter = int(ck.get("iteration", 0))
        best_elo = float(ck.get("best_elo", 0.0))
        history = list(ck.get("history", []))
        resumed_opt_state = ck.get("optimizer", None)
        print(f"  resumed from {resume_ckpt} at iteration {start_iter} (best_iter={best_iter})")
    else:
        model = build_teacher(
            preset=cfg["model_preset"],
            channels=args.channels,
            num_blocks=args.blocks,
        ).to(device)
        best_model = copy.deepcopy(model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model          : {model.num_blocks}x{model.channels} SE-ResNet ({n_params/1e6:.2f}M params)")
    print(f"  selfplay actor : {args.selfplay_actor}")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    if resumed_opt_state is not None:
        try:
            opt.load_state_dict(resumed_opt_state)
            print("  restored optimizer state from checkpoint")
        except Exception as exc:
            print(f"  WARNING: could not restore optimizer state ({exc}); starting fresh AdamW")
    buf = TeacherReplayBuffer(capacity=cfg["buffer_capacity"])
    if start_iter > 0 and os.path.exists(buf_path):
        if buf.load(buf_path):
            print(f"  loaded replay buffer: {buf.size:,} positions")

    # Save initial best checkpoint so downstream tools always have a valid file.
    if not os.path.exists(best_path):
        save_checkpoint(best_path, best_model, None, 0, best_elo, history)

    t_all = time.time()
    total_iters = cfg["iterations"]

    for it in range(start_iter + 1, total_iters + 1):
        it_t0 = time.time()
        # Early LR warmup + cosine decay schedule across iterations.
        lr_now = compute_iter_lr(
            it, total_iters, cfg["lr"], args.min_lr_frac,
            warmup_iters=args.warmup_iters,
        )
        for g in opt.param_groups:
            g["lr"] = lr_now

        # 1. Self-play using C++ Batched MCTS + GPU.
        # In modern AlphaZero/KataGo continuous mode ('latest'), self-play uses
        # the latest trained model every iteration instead of stalling on a stale
        # actor between periodic arena checkpoints.
        actor_model = model if args.selfplay_actor == "latest" else best_model
        use_resign = 1 if it >= cfg["resign_start_iter"] else 0
        sp_cfg = make_config(
            num_slots=cfg["num_slots"],
            total_games=cfg["games_per_iter"],
            full_sims=cfg["full_sims"],
            fast_sims=cfg["fast_sims"],
            full_search_prob=cfg["full_search_prob"],
            leaves_per_game=cfg["leaves_per_game"],
            dirichlet_alpha=0.30,
            dirichlet_eps=0.25,
            temp_init=1.0,
            temp_moves=24,
            temp_final=0.1,
            max_ply=args.max_ply,
            resign_enabled=use_resign,
            resign_threshold=-0.95,
            resign_check_frac=0.10,
            mode=0,
            num_threads=args.threads,
            seed=args.seed + it * 10007,
        )
        samples, sp_stats, sp_sec = run_batched_games(
            actor_model, sp_cfg, device, use_amp=use_amp, collect_samples=True
        )
        buf.add_samples(samples)

        evals_s = sp_stats["total_evals"] / max(sp_sec, 1e-6)
        avg_ply = sp_stats["total_plies"] / max(1, sp_stats["games_completed"])
        decisive = sp_stats["a_wins"] + sp_stats["b_wins"]
        print(
            f"\n[iter {it:3d}/{total_iters}] self-play: {sp_stats['games_completed']} games "
            f"({len(samples):,} pos, buf={buf.size:,}) in {sp_sec:.1f}s "
            f"({evals_s:,.0f} evals/s) | R{sp_stats['a_wins']} B{sp_stats['b_wins']} "
            f"D{sp_stats['draws']} (den={sp_stats['end_den']} rep={sp_stats['end_repetition']} "
            f"len={sp_stats['end_length']} res={sp_stats['end_resign']}) avg_ply={avg_ply:.1f}",
            flush=True,
        )
        if sp_stats["resign_checked_games"] > 0:
            fr = sp_stats["false_resign_games"] / sp_stats["resign_checked_games"]
            print(
                f"    resign check: {sp_stats['false_resign_games']}/"
                f"{sp_stats['resign_checked_games']} ({fr * 100:.1f}% false)",
                flush=True,
            )

        # 2. Train candidate Teacher on sliding-window replay buffer.
        tr_t0 = time.time()
        eff_steps = compute_iter_train_steps(
            buf.size, cfg["train_steps"], cfg["batch_size"],
            max_epochs_per_iter=args.max_epochs_per_iter,
        )
        metrics = train_iteration(
            model, opt, buf,
            steps=eff_steps,
            batch_size=cfg["batch_size"],
            max_ply=args.max_ply,
            mcts_wdl_weight=args.mcts_wdl_weight,
            device=device,
            use_amp=use_amp,
            seed=args.seed + it * 97,
            val_seed=args.seed,
        )
        tr_sec = time.time() - tr_t0
        print(
            f"    train ({tr_sec:.1f}s, steps={eff_steps}, lr={lr_now:.2e}): "
            f"pol={metrics['train_pol_loss']:.3f}/{metrics['val_pol_loss']:.3f}  "
            f"wdl={metrics['train_wdl_loss']:.3f}/{metrics['val_wdl_loss']:.3f}  "
            f"aux={metrics['train_aux_loss']:.3f}  "
            f"val_corr={metrics['val_corr_outcome']:+.3f}",
            flush=True,
        )

        rec = {
            "iteration": it,
            "lr": lr_now,
            "train_steps": eff_steps,
            "buffer_size": buf.size,
            "selfplay_seconds": round(sp_sec, 2),
            "evals_per_second": round(evals_s, 1),
            "selfplay_games": sp_stats["games_completed"],
            "selfplay_decisive_frac": round(decisive / max(1, sp_stats["games_completed"]), 4),
            "avg_ply": round(avg_ply, 1),
            **{k: round(v, 5) for k, v in metrics.items()},
        }

        # 3. Arena gating: candidate vs current best (paired openings!).
        promoted = False
        if cfg["arena_every"] > 0 and (it % cfg["arena_every"] == 0 or it == total_iters):
            ar_cfg = make_config(
                num_slots=min(cfg["num_slots"], cfg["arena_games"]),
                total_games=cfg["arena_games"],
                full_sims=cfg["arena_sims"],
                fast_sims=cfg["arena_sims"],
                full_search_prob=1.0,
                leaves_per_game=2,
                dirichlet_eps=0.0,
                temp_init=0.0,
                temp_moves=0,
                temp_final=0.0,
                random_plies=6,
                max_ply=args.max_ply,
                resign_enabled=0,
                mode=1,
                num_threads=args.threads,
                seed=args.seed + it * 31337,
            )
            _, ar_stats, ar_sec = run_batched_games(
                model, ar_cfg, device, model_b=best_model,
                use_amp=use_amp, collect_samples=False,
            )
            n_g = max(1, ar_stats["games_completed"])
            score = (ar_stats["a_wins"] + 0.5 * ar_stats["draws"]) / n_g
            delta_elo = elo_from_score(score)
            if score >= args.promote_threshold or best_iter == 0:
                best_model = copy.deepcopy(model)
                if best_iter > 0:
                    best_elo += max(0.0, delta_elo)
                best_iter = it
                promoted = True
            else:
                # Roll back to best (and reset stale AdamW moments) if candidate
                # regressed severely.
                if score < 0.42:
                    model.load_state_dict(best_model.state_dict())
                    opt.state.clear()
            print(
                f"    arena ({ar_sec:.1f}s): cand vs best = "
                f"{ar_stats['a_wins']}W/{ar_stats['b_wins']}L/{ar_stats['draws']}D "
                f"(score {score:.3f}, dElo {delta_elo:+.1f}) -> "
                f"{'PROMOTED' if promoted else 'kept best'}",
                flush=True,
            )
            rec["arena_score"] = round(score, 4)
            rec["arena_promoted"] = promoted
            rec["best_elo"] = round(best_elo, 1)
        elif cfg["arena_every"] == 0 or best_iter == 0:
            # Either arena gating is disabled (continuous promotion), OR this is
            # the very first trained iteration (replace untrained random init
            # immediately so best_teacher.pt is never untrained random weights).
            best_model = copy.deepcopy(model)
            best_iter = it
            promoted = True

        # 4. Benchmark against the C++ Handcrafted Alpha-Beta engine (`ab`).
        if cfg["bench_hc_every"] > 0 and (it % cfg["bench_hc_every"] == 0 or it == total_iters):
            hc_cfg = make_config(
                num_slots=min(args.threads, cfg["bench_hc_games"]),
                total_games=cfg["bench_hc_games"],
                full_sims=cfg["bench_hc_sims"],
                fast_sims=cfg["bench_hc_sims"],
                full_search_prob=1.0,
                leaves_per_game=1,
                dirichlet_eps=0.0,
                temp_init=0.0,
                temp_moves=0,
                temp_final=0.0,
                random_plies=6,
                max_ply=args.max_ply,
                resign_enabled=0,
                mode=2,
                ab_time_limit=cfg["bench_hc_ab_time"],
                num_threads=args.threads,
                seed=args.seed + it * 7919,
            )
            _, hc_stats, hc_sec = run_batched_games(
                best_model, hc_cfg, device, use_amp=use_amp, collect_samples=False
            )
            n_g = max(1, hc_stats["games_completed"])
            hc_score = (hc_stats["a_wins"] + 0.5 * hc_stats["draws"]) / n_g
            hc_elo = elo_from_score(hc_score)
            print(
                f"    vs handcrafted AB ({cfg['bench_hc_ab_time']}s/mv, {hc_sec:.1f}s): "
                f"{hc_stats['a_wins']}W/{hc_stats['b_wins']}L/{hc_stats['draws']}D "
                f"(score {hc_score:.3f}, Elo {hc_elo:+.1f})",
                flush=True,
            )
            rec["vs_hc_score"] = round(hc_score, 4)
            rec["vs_hc_elo"] = round(hc_elo, 1)

        rec["iter_minutes"] = round((time.time() - it_t0) / 60.0, 2)
        rec["total_minutes"] = round((time.time() - t_all) / 60.0, 2)
        history.append(rec)

        if promoted:
            save_checkpoint(best_path, best_model, None, it, best_elo, history)
        save_checkpoint(latest_path, model, opt, it, best_elo, history)
        _atomic_write_json(
            hist_path,
            {"preset": args.preset, "config": cfg, "history": history},
        )
        if args.save_buffer and (it % 5 == 0 or it == total_iters):
            buf.save(buf_path)

    print(f"\n==> Teacher RL training complete in {(time.time()-t_all)/60:.1f} min.")
    print(f"    Best teacher checkpoint : {best_path}")
    print(f"    History JSON            : {hist_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
