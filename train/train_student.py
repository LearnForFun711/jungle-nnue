#!/usr/bin/env python3
"""Train the Stockfish-style NNUE v4 Student Network from Teacher self-play data.

Implements the Stockfish NNUE training methodology:
  * Architecture: (1008 -> ft_hidden)x2 -> SCReLU -> h1 -> SCReLU -> h2 -> SCReLU -> 1
                  + direct Piece-Square Table (PSQT) residual head.
  * Loss: Stockfish WDL sigmoid power-2.5 loss:
        w_pred   = sigmoid(eval_cp / wdl_scale)
        w_target = (1 - lambda) * w_teacher + lambda * w_game_outcome
        loss     = mean(|w_pred - w_target| ^ 2.5)
  * Data hygiene:
      - Quiet-position filtering (skips tactical captures & random exploration moves)
      - Strict game-level train/validation split (zero trajectory leakage)
      - Exact horizontal mirror augmentation (2x data efficiency)
  * Optimization:
      - AdamW over ALL parameters (weights, biases, PSQT) with mandatory
        gradient & optimizer-coverage self-check before training
      - Stockfish weight clipping after every step for exact int8/int16 export
      - Cosine LR decay with linear warmup + Exponential Moving Average (EMA)
      - Full GPU-resident training on Colab A100 40GB

Example (Colab A100 40GB):
    python3 train/train_student.py \
        --data "data/student_shards/*.jbin" \
        --out runs/student_v4 \
        --ft-hidden 256 --h1 32 --h2 32 \
        --epochs 40 --batch 8192 --lr 1.5e-3 --result-weight 0.35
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
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataset import load_student_shards, split_by_games  # noqa: E402
from model_v4 import StockfishJungleNNUE, flip_boards_horizontal  # noqa: E402


def get_device():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def wdl_loss(eval_cp: torch.Tensor, w_target: torch.Tensor,
             wdl_scale: float, loss_type: str = "wdl_pow",
             power: float = 2.5, sample_weight: torch.Tensor = None) -> torch.Tensor:
    logits = eval_cp / float(wdl_scale)
    if loss_type == "bce":
        per = F.binary_cross_entropy_with_logits(logits, w_target, reduction="none")
    elif loss_type == "mse":
        w_pred = torch.sigmoid(logits)
        per = (w_pred - w_target).square()
    else:
        # Stockfish nnue-pytorch power-2.5 WDL loss (smoothly stabilized at 0).
        w_pred = torch.sigmoid(logits)
        per = (w_pred - w_target).abs().clamp_min(1e-7).pow(float(power))
    if sample_weight is not None:
        return (per * sample_weight).sum() / sample_weight.sum().clamp_min(1.0)
    return per.mean()


@torch.no_grad()
def update_ema(ema_model: StockfishJungleNNUE, model: StockfishJungleNNUE, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.mul_(decay).add_(p, alpha=1.0 - decay)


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


def save_student_ckpt(path: str, model: StockfishJungleNNUE, epoch: int,
                      val_loss: float, val_corr: float):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = path + ".tmp"
    payload = {
        "version": 4,
        "model": model.state_dict(),
        "config": model.config_dict(),
        "ft_hidden": model.ft_hidden,
        "h1_hidden": model.h1_hidden,
        "h2_hidden": model.h2_hidden,
        "epoch": epoch,
        "val_loss": val_loss,
        "corr": val_corr,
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


def evaluate_val(model: StockfishJungleNNUE, board_all, stm_all, w_target_all,
                 result_np, teacher_q_np, va_idx, device, resident: bool,
                 wdl_scale: float, loss_type: str, power: float,
                 batch_size: int = 8192):
    model.eval()
    loss_sum = 0.0
    n_seen = 0
    preds = []
    q_diffs = []
    with torch.no_grad():
        for i in range(0, len(va_idx), batch_size):
            idx = va_idx[i:i + batch_size]
            ti = torch.from_numpy(idx)
            if resident:
                td = ti.to(device)
                b = board_all[td].long()
                s = stm_all[td]
                wt = w_target_all[td]
            else:
                b = board_all[ti].to(device).long()
                s = stm_all[ti].to(device)
                wt = w_target_all[ti].to(device)

            ev = model(b, s).float()
            loss = wdl_loss(ev, wt.float(), wdl_scale, loss_type, power)
            loss_sum += float(loss.item()) * len(idx)
            n_seen += len(idx)
            preds.append(ev.cpu().numpy())

            # Measure float-vs-int quantization gap on first val batch.
            if i == 0:
                ev_q = model.forward_quantized(b[:512], s[:512]).float()
                q_diffs.append(float((ev[:512] - ev_q).abs().mean().item()))

    all_preds = np.concatenate(preds) if preds else np.zeros(1, dtype=np.float32)
    r_val = result_np[va_idx]
    tq_val = teacher_q_np[va_idx]

    corr_out = 0.0
    if all_preds.std() > 1e-6 and r_val.std() > 1e-6:
        corr_out = float(np.corrcoef(all_preds, r_val)[0, 1])
    corr_tea = 0.0
    if all_preds.std() > 1e-6 and tq_val.std() > 1e-6:
        corr_tea = float(np.corrcoef(all_preds, tq_val)[0, 1])

    # Sign accuracy on decisive validation positions.
    dec = np.abs(r_val) > 0.5
    sign_acc = float(((all_preds[dec] > 0) == (r_val[dec] > 0)).mean()) if dec.sum() > 0 else 0.0

    return {
        "val_loss": loss_sum / max(1, n_seen),
        "val_corr_outcome": corr_out,
        "val_corr_teacher": corr_tea,
        "val_sign_acc": sign_acc,
        "eval_mean_cp": float(all_preds.mean()),
        "eval_std_cp": float(all_preds.std()),
        "quant_mae_cp": float(q_diffs[0]) if q_diffs else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Train Stockfish NNUE v4 Student from Teacher data")
    ap.add_argument("--data", required=True,
                    help="glob (or comma-separated globs) for .jbin and/or .bin shards")
    ap.add_argument("--out", default="runs/student_v4")
    ap.add_argument("--ft-hidden", type=int, default=256)
    ap.add_argument("--h1", type=int, default=32)
    ap.add_argument("--h2", type=int, default=32)
    ap.add_argument("--eval-scale", type=float, default=400.0)
    ap.add_argument("--wdl-scale", type=float, default=400.0)
    ap.add_argument("--result-weight", type=float, default=0.35,
                    help="weight lambda on game outcome in WDL blend (1-lambda)*teacher + lambda*outcome")
    ap.add_argument("--loss", default="wdl_pow", choices=("wdl_pow", "bce", "mse"))
    ap.add_argument("--power", type=float, default=2.5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--budget-minutes", type=float, default=0.0,
                    help="optional wall-clock budget in minutes (re-aims cosine LR)")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr-frac", type=float, default=0.02)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--keep-tactical", action="store_true",
                    help="do NOT filter out tactical capture positions")
    ap.add_argument("--keep-random", action="store_true",
                    help="do NOT filter out random exploration moves")
    ap.add_argument("--min-ply", type=int, default=0)
    ap.add_argument("--no-augment", action="store_true",
                    help="disable horizontal mirror symmetry augmentation")
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    device = get_device()

    print(f"=== Stockfish NNUE v4 Student Training ===")
    print(f"  device        : {device}")
    print(f"  architecture  : (1008 -> {args.ft_hidden})x2 -> SCReLU -> {args.h1} -> {args.h2} -> 1 + PSQT")
    print(f"  loss          : {args.loss} (power={args.power}, wdl_scale={args.wdl_scale}, result_weight={args.result_weight})")

    t0 = time.time()
    ds = load_student_shards(
        args.data,
        skip_tactical=not args.keep_tactical,
        skip_random=not args.keep_random,
        min_ply=args.min_ply,
    )
    n = len(ds["stm"])
    n_games = int(len(np.unique(ds["game_ids"])))
    print(f"  loaded        : {n:,} positions across {n_games:,} games in {time.time()-t0:.1f}s", flush=True)
    if n < 32:
        print(f"ERROR: only {n} positions after filtering", file=sys.stderr)
        return 2

    # Game-level train/val split (zero leakage).
    tr_idx, va_idx = split_by_games(ds["game_ids"], val_fraction=args.val_fraction, seed=args.seed)
    print(f"  split (games) : train {len(tr_idx):,} | val {len(va_idx):,}", flush=True)

    # WDL targets in [0, 1].
    w_game = 0.5 * (ds["result"] + 1.0)
    w_teacher = ds["teacher_wdl"]
    lam = float(args.result_weight)
    w_target = ((1.0 - lam) * w_teacher + lam * w_game).astype(np.float32)

    # Diagnostic on dataset teacher quality.
    if ds["teacher_q"].std() > 1e-6 and ds["result"].std() > 1e-6:
        t_corr = float(np.corrcoef(ds["teacher_q"], ds["result"])[0, 1])
        print(f"  data quality  : teacher corr(outcome) = {t_corr:+.4f}, "
              f"decisive = {(np.abs(ds['result']) > 0.5).mean()*100:.1f}%", flush=True)

    board_t = torch.from_numpy(ds["board"])
    stm_t = torch.from_numpy(ds["stm"])
    w_target_t = torch.from_numpy(w_target)

    gpu_bytes = (
        board_t.numel() * board_t.element_size()
        + stm_t.numel() * stm_t.element_size()
        + w_target_t.numel() * w_target_t.element_size()
    )
    if device.type == "cuda" and gpu_bytes < 16e9:
        board_all = board_t.to(device)
        stm_all = stm_t.to(device)
        w_target_all = w_target_t.to(device)
        resident = True
    else:
        board_all, stm_all, w_target_all = board_t, stm_t, w_target_t
        resident = False
    print(f"  GPU resident  : {resident} ({gpu_bytes/1e6:.1f} MB)", flush=True)

    model = StockfishJungleNNUE(
        ft_hidden=args.ft_hidden,
        h1_hidden=args.h1,
        h2_hidden=args.h2,
        qa=128,
        qb=64,
        eval_scale=args.eval_scale,
    ).to(device)
    if args.resume:
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"  resumed from  : {args.resume}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters    : {n_params:,}", flush=True)

    # Separate weight decay: apply weight decay to linear weights, NOT to biases or PSQT.
    # Give PSQT a higher LR because it directly outputs centipawns (~100s) while
    # hidden weights are in [-1.98, 1.98].
    decay_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and not (name.endswith("bias") or name == "psqt")
    ]
    bias_params = [
        p for name, p in model.named_parameters()
        if p.requires_grad and name.endswith("bias")
    ]
    psqt_params = [model.psqt]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "lr": args.lr, "weight_decay": args.weight_decay, "lr_mult": 1.0},
            {"params": bias_params, "lr": args.lr, "weight_decay": 0.0, "lr_mult": 1.0},
            {"params": psqt_params, "lr": args.lr * 20.0, "weight_decay": 0.0, "lr_mult": 20.0},
        ],
        betas=(0.9, 0.999),
    )

    # Mandatory self-check #1: EVERY trainable parameter is in the optimizer.
    opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    missing = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in opt_ids]
    if missing:
        raise RuntimeError(f"parameters missing from optimizer: {missing}")

    # Mandatory self-check #2: EVERY parameter receives a non-zero gradient.
    probe_idx = tr_idx[: min(512, len(tr_idx))]
    pb = board_t[probe_idx].to(device).long()
    ps = stm_t[probe_idx].to(device)
    pw = w_target_t[probe_idx].to(device)
    model.train()
    opt.zero_grad(set_to_none=True)
    ploss = wdl_loss(model(pb, ps), pw, args.wdl_scale, args.loss, args.power)
    ploss.backward()
    dead = [n for n, p in model.named_parameters() if p.grad is None or float(p.grad.abs().max()) == 0.0]
    opt.zero_grad(set_to_none=True)
    if dead:
        print(f"ERROR: parameters with zero gradient: {dead}", file=sys.stderr)
        return 3
    print("  self-check    : PASS (all parameters in optimizer and receiving gradients)", flush=True)

    ema_model = copy.deepcopy(model)

    steps_per_epoch = max(1, (len(tr_idx) + args.batch - 1) // args.batch)
    budget = float(args.budget_minutes)
    max_epochs = args.epochs if budget <= 0 else 10 ** 6
    total_steps = steps_per_epoch * max(1, args.epochs)
    warmup = min(max(1, args.warmup_steps), max(1, total_steps // 10))

    def lr_at(s):
        if s < warmup:
            return args.lr * float(s + 1) / float(warmup)
        p = min(1.0, float(s - warmup) / float(max(1, total_steps - warmup)))
        return args.lr * (args.min_lr_frac + (1.0 - args.min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * p)))

    use_amp = (device.type == "cuda") and torch.cuda.is_bf16_supported()
    best_val_loss = float("inf")
    best_corr = -2.0
    curve = []
    step = 0
    epoch = 0
    vm = None
    t_start = time.time()
    stop = False

    for ep in range(1, max_epochs + 1):
        if budget > 0 and (time.time() - t_start) / 60.0 >= budget:
            print("  time budget reached, stopping", flush=True)
            break
        epoch = ep

        model.train()
        rng = np.random.default_rng(args.seed + epoch)
        perm = tr_idx.copy()
        rng.shuffle(perm)

        tr_loss_sum = 0.0
        tr_seen = 0
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            if len(idx) == 0:
                continue
            if resident:
                ti = torch.from_numpy(idx).to(device)
                b = board_all[ti].long()
                s = stm_all[ti]
                wt = w_target_all[ti]
            else:
                ti = torch.from_numpy(idx)
                b = board_t[ti].to(device).long()
                s = stm_t[ti].to(device)
                wt = w_target_t[ti].to(device)

            if not args.no_augment:
                flip_mask = torch.from_numpy(rng.random(len(idx)) < 0.5).to(device)
                if bool(flip_mask.any()):
                    b = b.clone()
                    b[flip_mask] = flip_boards_horizontal(b[flip_mask])

            lr_now = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr_now * g["lr_mult"]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ev = model(b, s)
                loss = wdl_loss(ev.float(), wt.float(), args.wdl_scale, args.loss, args.power)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            model.clip_weights()
            update_ema(ema_model, model, args.ema_decay if step > 50 else 0.0)

            tr_loss_sum += float(loss.item()) * len(idx)
            tr_seen += len(idx)
            step += 1

            if budget > 0 and (time.time() - t_start) / 60.0 >= budget:
                stop = True
                break

        eval_model = ema_model if step > 50 else model
        vm = evaluate_val(
            eval_model, board_all, stm_all, w_target_all,
            ds["result"], ds["teacher_q"], va_idx, device, resident,
            args.wdl_scale, args.loss, args.power, batch_size=args.batch,
        )
        tr_loss = tr_loss_sum / max(1, tr_seen)
        el_min = (time.time() - t_start) / 60.0
        print(
            f"epoch {epoch:3d}: tr_loss {tr_loss:.6f}  val_loss {vm['val_loss']:.6f}  "
            f"corr(out) {vm['val_corr_outcome']:+.4f}  corr(tea) {vm['val_corr_teacher']:+.4f}  "
            f"sign {vm['val_sign_acc']*100:5.1f}%  std {vm['eval_std_cp']:5.0f}cp  "
            f"q_mae {vm['quant_mae_cp']:.2f}cp  ({el_min:.1f}m)",
            flush=True,
        )

        if budget > 0:
            epochs_est = max(epoch + 1, int(budget / max(el_min / epoch, 1e-6)))
            total_steps = max(warmup + 1, steps_per_epoch * epochs_est)

        if math.isfinite(vm["val_loss"]) and vm["val_loss"] < best_val_loss:
            best_val_loss = vm["val_loss"]
            save_student_ckpt(os.path.join(args.out, "best.pt"), eval_model,
                              epoch, vm["val_loss"], vm["val_corr_outcome"])
            eval_model.export_v4(os.path.join(args.out, "best_student.nnue"))
        if math.isfinite(vm["val_corr_outcome"]) and vm["val_corr_outcome"] > best_corr:
            best_corr = vm["val_corr_outcome"]
            save_student_ckpt(os.path.join(args.out, "best_corr.pt"), eval_model,
                              epoch, vm["val_loss"], vm["val_corr_outcome"])
            eval_model.export_v4(os.path.join(args.out, "best_student_corr.nnue"))

        curve.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 6),
            **{k: round(v, 6) for k, v in vm.items()},
            "minutes": round(el_min, 2),
        })
        _atomic_write_json(
            os.path.join(args.out, "history.json"),
            {
                "config": eval_model.config_dict(),
                "completed": False,
                "target_epochs": args.epochs if budget <= 0 else None,
                "best_val_loss": best_val_loss,
                "best_corr": best_corr,
                "curve": curve,
            },
        )

        if stop:
            break

    final_model = ema_model if step > 50 else model
    if vm is None:
        vm = evaluate_val(
            final_model, board_all, stm_all, w_target_all,
            ds["result"], ds["teacher_q"], va_idx, device, resident,
            args.wdl_scale, args.loss, args.power, batch_size=args.batch,
        )
        best_val_loss = vm["val_loss"]
        best_corr = vm["val_corr_outcome"]
        save_student_ckpt(os.path.join(args.out, "best.pt"), final_model,
                          epoch, vm["val_loss"], vm["val_corr_outcome"])
        final_model.export_v4(os.path.join(args.out, "best_student.nnue"))
        save_student_ckpt(os.path.join(args.out, "best_corr.pt"), final_model,
                          epoch, vm["val_loss"], vm["val_corr_outcome"])
        final_model.export_v4(os.path.join(args.out, "best_student_corr.nnue"))
        curve.append({
            "epoch": epoch,
            "train_loss": None,
            **{k: round(v, 6) for k, v in vm.items()},
            "minutes": round((time.time() - t_start) / 60.0, 2),
        })
    save_student_ckpt(os.path.join(args.out, "last.pt"),
                      final_model, epoch, vm["val_loss"], vm["val_corr_outcome"])
    _atomic_write_json(
        os.path.join(args.out, "history.json"),
        {
            "config": final_model.config_dict(),
            "completed": True,
            "target_epochs": args.epochs if budget <= 0 else None,
            "best_val_loss": best_val_loss,
            "best_corr": best_corr,
            "curve": curve,
        },
    )
    print(f"\n==> Student training done. best val_loss={best_val_loss:.6f}  best corr={best_corr:+.4f}")
    print(f"    exported: {os.path.join(args.out, 'best_student.nnue')}")
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
