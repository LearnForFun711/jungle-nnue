#!/usr/bin/env python3
"""Generate the end-to-end Colab A100 (40GB VRAM) notebook for:
  Phase 1: AlphaZero/KataGo MCTS + RL Teacher Model (SE-ResNet Policy + WDL Value)
  Phase 2: Teacher-Guided Stockfish Data Generation (quiet-filtered .jbin shards)
  Phase 3: Stockfish NNUE v4 Student Training (SCReLU + PSQT + WDL Sigmoid Loss)
  Phase 4: Bit-Exact C++ Parity Verification & Paired-Opening Match vs Handcrafted Engine

Output: colab/alphazero_stockfish_a100.ipynb
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "colab", "alphazero_stockfish_a100.ipynb")


def md(text):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.strip().splitlines(keepends=True),
    }


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip().splitlines(keepends=True),
    }


CELLS = [
    md("""
# Jungle Chess — AlphaZero/KataGo RL Teacher → Stockfish NNUE v4 Student (Colab A100 40GB)

This notebook trains a **superhuman Jungle Chess engine from scratch (zero external data)** in two stages:

1. **Phase 1 — MCTS + RL Teacher Model (`teacher/train_teacher.py`)**:
   A Squeeze-and-Excitation ResNet (`SE-ResNet`) with a **252-action spatial Policy head**, **3-class WDL Value head**, and **KataGo final-margin auxiliary head**, driven by our multi-threaded **C++ Batched MCTS engine** (`libteacher_mcts.so`) with batched BF16/TF32 A100 GPU inference, KataGo playout cap randomization, FPU reduction, true Dirichlet noise, and exact 3-fold repetition & 1-move den-win solving.
2. **Phase 2 — Stockfish-Grade Data Generation (`teacher/generate_student_data.py`)**:
   Uses the trained Teacher Model on the A100 GPU to generate diverse games (paired random openings + Stockfish `gensfen`-style occasional random exploration plies), saving compact 72-byte `.jbin` shards with Teacher WDL, high-precision search Q, game outcomes, and quiet/tactical flags.
3. **Phase 3 — Stockfish NNUE v4 Student Model (`train/train_student.py`)**:
   Trains a blazing-fast Stockfish-style NNUE (`(1008 -> FT)x2 -> SCReLU -> H1 -> SCReLU -> H2 -> SCReLU -> 1` + direct **PSQT** residual, int16 incremental accumulators + int8 hidden layers) using **Stockfish WDL sigmoid power-2.5 loss**, quiet-position filtering, horizontal mirror symmetry augmentation, game-level validation split, Stockfish weight clipping, and EMA.
4. **Phase 4 — Verification & Paired-Opening Match vs Handcrafted Engine**:
   Proves bit-exact PyTorch ↔ C++ inference parity (`verify_nnue.py`), exact incremental accumulator parity (`nnue_check`), and plays a paired-opening match (`--random-plies 6`) against the handcrafted alpha-beta engine (`ab`).

**Before running**:
* `Runtime ▸ Change runtime type ▸ A100 GPU` (40 GB VRAM).
* Optionally enable Google Drive persistence in Cell 1 so Colab disconnects never lose checkpoints.
"""),
    md("## 1. Hardware Check & Workspace / Google Drive Setup"),
    code("""
import os

import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU detected -- select an A100 GPU runtime.")

props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name} | VRAM: {props.total_memory / 1e9:.1f} GB | SMs: {props.multi_processor_count}")
print("CPUs:", os.cpu_count())

# Optional: mount Google Drive so checkpoints survive Colab runtime resets.
USE_DRIVE = False  # Set True to save checkpoints & shards to Google Drive
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK_DIR = "/content/drive/MyDrive/jungle-nnue-a100"
else:
    WORK_DIR = "/content/jungle-nnue-a100"

os.makedirs(WORK_DIR, exist_ok=True)
TEACHER_DIR = os.path.join(WORK_DIR, "teacher")
SHARD_DIR   = os.path.join(WORK_DIR, "student_shards")
STUDENT_DIR = os.path.join(WORK_DIR, "students")
os.makedirs(TEACHER_DIR, exist_ok=True)
os.makedirs(SHARD_DIR, exist_ok=True)
os.makedirs(STUDENT_DIR, exist_ok=True)
print("WORK_DIR:", WORK_DIR)
"""),
    md("## 2. Clone Repository (`alphazero-stockfish-nnue` branch), Build C++ Engines & Run Sanity Checks"),
    code("""
import os, subprocess, sys

REPO_URL = "https://github.com/LearnForFun711/jungle-nnue.git"
BRANCH   = "alphazero-stockfish-nnue"

def find_project():
    if os.path.isfile("teacher/train_teacher.py"):
        return os.getcwd()
    if os.path.isdir("/content/jungle-nnue/teacher"):
        return "/content/jungle-nnue"
    return None

root = find_project()
if root is None:
    r = subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, "/content/jungle-nnue"])
    if r.returncode != 0:
        # Fallback if branch not yet pushed: clone default and create/fetch.
        subprocess.run(["git", "clone", REPO_URL, "/content/jungle-nnue"], check=True)
    root = "/content/jungle-nnue"

os.chdir(root)
subprocess.run(["git", "fetch", "origin", BRANCH], capture_output=True)
subprocess.run(["git", "checkout", BRANCH], capture_output=True)
subprocess.run(["git", "reset", "--hard", f"origin/{BRANCH}"], capture_output=True)
print("Project:", os.getcwd(), "| commit:",
      subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                     capture_output=True, text=True).stdout.strip())

# Build all C++ engines (including libteacher_mcts.so, match, nnue_check, libjungle.so)
ncpu = str(os.cpu_count() or 4)
subprocess.run(["make", "-C", "engine", "clean"], check=True)
subprocess.run(["make", "-C", "engine", "NATIVE=1", f"-j{ncpu}"], check=True)

# Fast sanity checks: rules golden test, harness winner check, 252-action bijection
subprocess.run([sys.executable, "scripts/verify_golden.py"], check=True)
subprocess.run(["./engine/build/game_check", "--games", "8", "--time", "0.02"], check=True)
sys.path.insert(0, os.getcwd())
from teacher.mcts_bridge import load_teacher_lib
errs = load_teacher_lib().tmcts_verify_action_bijection(100, 100, 2026)
assert errs == 0, f"Action bijection failed with {errs} errors"
print("PASS: C++ engine, rules, match harness, and 252-action bijection verified.")
"""),
    md("""
## 3. Phase 1 — Train the MCTS + RL Teacher Model on A100 40GB

Choose a preset based on your Colab session length:
* **`a100-fast`** (~1–2 hours): 6-block 96-ch SE-ResNet, 25 iterations × 256 games/iter (6,400 RL games).
* **`a100-strong`** (~4–6 hours): 10-block 128-ch SE-ResNet, 60 iterations × 512 games/iter (30,720 RL games).

The loop automatically checkpoints every iteration to `WORK_DIR/teacher/` (and resumes cleanly if you re-run the cell!), gates updates via paired-opening Arena matches, and benchmarks the Teacher directly against the handcrafted C++ alpha-beta engine (`ab`) every 5 iterations.
"""),
    code("""
import os, subprocess, sys

TEACHER_DIR = os.path.join(WORK_DIR, "teacher")
PRESET      = os.environ.get("TEACHER_PRESET", "a100-strong")  # "a100-fast" or "a100-strong"
# Optional overrides (set to 0 to use preset defaults):
ITERATIONS     = int(os.environ.get("TEACHER_ITERS", "0"))
GAMES_PER_ITER = int(os.environ.get("TEACHER_GAMES", "0"))

cmd = [
    sys.executable, "-u", "teacher/train_teacher.py",
    "--preset", PRESET,
    "--out", TEACHER_DIR,
    "--threads", str(min(12, os.cpu_count() or 4)),
    "--save-buffer",
]
if ITERATIONS > 0:
    cmd += ["--iterations", str(ITERATIONS)]
if GAMES_PER_ITER > 0:
    cmd += ["--games-per-iter", str(GAMES_PER_ITER)]
if os.path.exists(os.path.join(TEACHER_DIR, "latest_teacher.pt")):
    cmd += ["--resume", TEACHER_DIR]
    print("Resuming Teacher RL from", TEACHER_DIR)

print("Running:", " ".join(cmd))
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
if rc != 0:
    raise SystemExit(f"Teacher training failed with exit code {rc}")
"""),
    md("## 4. Plot Teacher RL Learning Curves & Strength vs Handcrafted Engine"),
    code("""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

hist_path = os.path.join(TEACHER_DIR, "teacher_history.json")
with open(hist_path) as f:
    hist = json.load(f)["history"]
iters = [h["iteration"] for h in hist]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(iters, [h["train_pol_loss"] for h in hist], label="train pol")
axes[0].plot(iters, [h["val_pol_loss"] for h in hist], label="val pol")
axes[0].set_title("Policy Cross-Entropy")
axes[0].set_xlabel("iteration")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(iters, [h["train_wdl_loss"] for h in hist], label="train wdl")
axes[1].plot(iters, [h["val_wdl_loss"] for h in hist], label="val wdl")
axes[1].set_title("WDL Value Cross-Entropy")
axes[1].set_xlabel("iteration")
axes[1].legend(); axes[1].grid(alpha=0.3)

hc_pts = [(h["iteration"], h["vs_hc_score"]) for h in hist if "vs_hc_score" in h]
if hc_pts:
    axes[2].plot([p[0] for p in hc_pts], [p[1] for p in hc_pts], marker="o", color="tab:green", label="Teacher score vs HC")
    axes[2].axhline(0.5, color="grey", linestyle=":", label="50% (equal)")
axes[2].set_ylim(-0.05, 1.05)
axes[2].set_title("Teacher MCTS vs Handcrafted AB")
axes[2].set_xlabel("iteration")
axes[2].legend(); axes[2].grid(alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(WORK_DIR, "teacher_curves.png")
plt.savefig(plot_path, dpi=130)
display(Image(filename=plot_path))
"""),
    md("""
## 5. Phase 2 — Generate Stockfish Student Training Data from the Trained Teacher

Uses `best_teacher.pt` on the A100 GPU to play diverse games with random openings (`--random-plies 6`) and occasional random exploration moves (`--random-move-prob 0.04`), recording exact Teacher WDL, high-precision search Q, game outcomes, and quiet/tactical flags into 72-byte `.jbin` shards.

Shards are generated incrementally (`shard_00.jbin`, `shard_01.jbin`, ...), so re-running resumes cleanly if interrupted.
"""),
    code("""
import glob, os, subprocess, sys

SHARD_DIR       = os.path.join(WORK_DIR, "student_shards")
BEST_TEACHER    = os.path.join(TEACHER_DIR, "best_teacher.pt")
NUM_SHARDS      = int(os.environ.get("DISTILL_SHARDS", "4"))
GAMES_PER_SHARD = int(os.environ.get("DISTILL_GAMES_PER_SHARD", "4096"))
DISTILL_SIMS    = int(os.environ.get("DISTILL_SIMS", "200"))

os.makedirs(SHARD_DIR, exist_ok=True)
for s in range(NUM_SHARDS):
    shard_path = os.path.join(SHARD_DIR, f"shard_{s:02d}.jbin")
    if os.path.exists(shard_path):
        sz = os.path.getsize(shard_path)
        if sz > 0 and sz % 72 == 0:
            print(f"shard {s:02d} already exists ({sz/1e6:.1f} MB, {sz//72:,} pos), skipping")
            continue
        print(f"WARNING: shard {s:02d} is empty or truncated ({sz} bytes); regenerating", flush=True)
    print(f"\\n=== Generating student shard {s+1}/{NUM_SHARDS} ({GAMES_PER_SHARD} games @ {DISTILL_SIMS} sims) ===", flush=True)
    cmd = [
        sys.executable, "-u", "teacher/generate_student_data.py",
        "--teacher", BEST_TEACHER,
        "--out", shard_path,
        "--games", str(GAMES_PER_SHARD),
        "--sims", str(DISTILL_SIMS),
        "--num-slots", "256",
        "--leaves-per-game", "4",
        "--random-plies", "6",
        "--random-move-prob", "0.04",
        "--threads", str(min(12, os.cpu_count() or 4)),
        "--seed", str(500000 + s * 1009),
    ]
    subprocess.run(cmd, check=True)

shards = sorted(glob.glob(os.path.join(SHARD_DIR, "*.jbin")))
total_pos = sum(os.path.getsize(p) // 72 for p in shards)
print(f"\\nTotal generated student dataset: {len(shards)} shards, {total_pos:,} positions")
"""),
    md("""
## 6. Phase 3 — Train Stockfish NNUE v4 Student Networks

Trains fast Stockfish-style NNUE v4 students (`(1008 -> FT)x2 -> SCReLU -> H1 -> SCReLU -> H2 -> SCReLU -> 1` + PSQT) using **Stockfish WDL sigmoid power-2.5 loss**, quiet-position filtering, game-level validation split, horizontal mirror augmentation, weight clipping, and EMA.

We train four candidate architectures (`128/32/32`, `192/32/32`, `256/16/32`, `256/32/32`) so we can pick the fastest-and-strongest network by real playing strength in Phase 4. Already-trained candidates are skipped automatically on resume (set `FORCE_RETRAIN_STUDENTS=1` to overwrite).
"""),
    code("""
import json, os, subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

STUDENT_DIR = globals().get("STUDENT_DIR", os.path.join(WORK_DIR, "students"))
SHARD_DIR   = globals().get("SHARD_DIR", os.path.join(WORK_DIR, "student_shards"))
os.makedirs(STUDENT_DIR, exist_ok=True)

# (ft_hidden, h1, h2, result_weight)
STUDENT_CONFIGS = [
    (128, 32, 32, 0.30),
    (192, 32, 32, 0.30),
    (256, 16, 32, 0.30),
    (256, 32, 32, 0.35),
]
STUDENT_EPOCHS = int(os.environ.get("STUDENT_EPOCHS", "50"))
FORCE_RETRAIN  = os.environ.get("FORCE_RETRAIN_STUDENTS", "0") == "1"
SHARD_GLOB = os.path.join(SHARD_DIR, "*.jbin")

def _is_student_complete(out_dir, target_epochs):
    req = ("best_student.nnue", "best.pt", "last.pt", "history.json")
    if not all(os.path.exists(os.path.join(out_dir, fn)) for fn in req):
        return False
    try:
        with open(os.path.join(out_dir, "history.json")) as f:
            h = json.load(f)
    except Exception:
        return False
    if "completed" in h:
        return bool(h["completed"])
    return len(h.get("curve", [])) >= target_epochs

candidates = []
for ft, h1, h2, rw in STUDENT_CONFIGS:
    name = f"sf_v4_{ft}_{h1}_{h2}_rw{int(rw*100)}"
    out_dir = os.path.join(STUDENT_DIR, name)
    if not FORCE_RETRAIN and _is_student_complete(out_dir, STUDENT_EPOCHS):
        print(f"=== Skipping {name} (already completed; set FORCE_RETRAIN_STUDENTS=1 to retrain) ===")
        candidates.append((name, out_dir))
        continue
    print(f"\\n=== Training Stockfish NNUE v4 candidate: {name} ===", flush=True)
    cmd = [
        sys.executable, "-u", "train/train_student.py",
        "--data", SHARD_GLOB,
        "--out", out_dir,
        "--ft-hidden", str(ft),
        "--h1", str(h1),
        "--h2", str(h2),
        "--epochs", str(STUDENT_EPOCHS),
        "--batch", "8192",
        "--lr", "1.5e-3",
        "--result-weight", str(rw),
        "--loss", "wdl_pow",
        "--power", "2.5",
        "--wdl-scale", "400.0",
        "--eval-scale", "400.0",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise SystemExit(f"Student training failed for {name}")
    candidates.append((name, out_dir))

# Plot student learning curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for name, out_dir in candidates:
    with open(os.path.join(out_dir, "history.json")) as f:
        h = json.load(f)["curve"]
    ep = [r["epoch"] for r in h]
    axes[0].plot(ep, [r["val_loss"] for r in h], label=name)
    axes[1].plot(ep, [r["val_corr_outcome"] for r in h], label=name)
axes[0].set_title("Student Validation WDL Loss (lower is better)")
axes[0].set_xlabel("epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].set_title("Student Game-Level Val Corr(Outcome) (higher is better)")
axes[1].set_xlabel("epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
splot = os.path.join(WORK_DIR, "student_curves.png")
plt.savefig(splot, dpi=130)
display(Image(filename=splot))
"""),
    md("""
## 7. Phase 4 — Bit-Exact C++ Parity Verification & Paired-Opening Match vs Handcrafted Engine

Every trained Student candidate — including both `best_student.nnue` (lowest `val_loss`) and `best_student_corr.nnue` (highest `val_corr_outcome`, whenever distinct) — is checked for:
1. **Bit-exact PyTorch ↔ C++ forward pass parity** (`scripts/verify_nnue.py`).
2. **Exact incremental accumulator & PSQT parity** (`./engine/build/nnue_check`).
3. **Real playing strength** against the handcrafted C++ engine (`ab`) using **paired random openings** (`--random-plies 6`) so every opening is played from both Red and Black!
"""),
    code("""
import filecmp, json, os, shutil, subprocess, sys

STUDENT_DIR  = globals().get("STUDENT_DIR", os.path.join(WORK_DIR, "students"))
THREADS      = str(os.cpu_count() or 4)
SCREEN_GAMES = int(os.environ.get("SCREEN_GAMES", "80"))
SCREEN_TIME  = float(os.environ.get("SCREEN_TIME", "0.20"))
FINAL_GAMES  = int(os.environ.get("FINAL_GAMES", "200"))
FINAL_TIME   = float(os.environ.get("FINAL_TIME", "0.50"))

# Auto-discover trained candidates on disk if resuming directly at Phase 4.
if "candidates" not in globals() or not candidates:
    candidates = [
        (d, os.path.join(STUDENT_DIR, d))
        for d in sorted(os.listdir(STUDENT_DIR))
        if os.path.exists(os.path.join(STUDENT_DIR, d, "best_student.nnue"))
        and os.path.exists(os.path.join(STUDENT_DIR, d, "best.pt"))
    ]
if not candidates:
    raise SystemExit(f"No trained Student models found in {STUDENT_DIR}")

# Screen both best-val-loss (`best_student.nnue`) and best-val-corr
# (`best_student_corr.nnue`, whenever distinct) so we never leave Elo on the
# table when val_corr_outcome peaks at a different epoch than val_loss.
entries = []
for name, out_dir in candidates:
    ckpt = os.path.join(out_dir, "best.pt")
    net  = os.path.join(out_dir, "best_student.nnue")
    entries.append((name, ckpt, net))
    corr_ckpt = os.path.join(out_dir, "best_corr.pt")
    corr_net  = os.path.join(out_dir, "best_student_corr.nnue")
    if os.path.exists(corr_ckpt) and os.path.exists(corr_net):
        if not filecmp.cmp(net, corr_net, shallow=False):
            entries.append((f"{name}:corr", corr_ckpt, corr_net))
        else:
            print(f"Skipping {name}:corr (identical to best_student.nnue)")

results = []
for name, ckpt, net in entries:
    print(f"\\n=== Verifying {name} ===")
    subprocess.run([sys.executable, "scripts/verify_nnue.py",
                    "--checkpoint", ckpt, "--net", net,
                    "--verify-existing", "--positions", "200"], check=True)
    subprocess.run(["./engine/build/nnue_check", net, "20", "80"], check=True)

    print(f"Playing {SCREEN_GAMES} paired games vs handcrafted AB @ {SCREEN_TIME}s/move...", flush=True)
    proc = subprocess.run(
        ["./engine/build/match", "--games", str(SCREEN_GAMES), "--threads", THREADS,
         "--time", str(SCREEN_TIME), "--random-plies", "6",
         "--engine-a", f"ab:nnue={net}", "--engine-b", "ab"],
        capture_output=True, text=True, check=True,
    )
    d = json.loads(proc.stdout)
    d["candidate"] = name
    d["net"] = net
    print(f"  {name}: {d['a_wins']}W/{d['b_wins']}L/{d['draws']}D  score={d['score_a']:.3f}  "
          f"Elo={d['elo_a']:+.1f}  nps={d['speed_a']['avg_nodes_per_move']:.0f} vs HC {d['speed_b']['avg_nodes_per_move']:.0f}")
    results.append((d["score_a"], d["elo_a"], name, net, d))

results.sort(key=lambda r: (r[0], r[1]), reverse=True)
best_score, best_elo, best_name, best_net, _ = results[0]
print(f"\\n==> Winner of screening: {best_name} (score={best_score:.3f}, Elo={best_elo:+.1f})")
print(f"==> Running final acceptance match: {FINAL_GAMES} paired games @ {FINAL_TIME}s/move vs handcrafted AB...", flush=True)

final_proc = subprocess.run(
    ["./engine/build/match", "--games", str(FINAL_GAMES), "--threads", THREADS,
     "--time", str(FINAL_TIME), "--random-plies", "6",
     "--engine-a", f"ab:nnue={best_net}", "--engine-b", "ab"],
    capture_output=True, text=True, check=True,
)
final_d = json.loads(final_proc.stdout)
print(json.dumps(final_d, indent=2))
ci = final_d["score_ci95"]
print(f"\\nFINAL RESULT vs HANDCRAFTED: score {final_d['score_a']:.3f}  "
      f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]  Elo {final_d['elo_a']:+.1f}")

BEST_OUT = os.path.join(WORK_DIR, "net_student_best.nnue")
best_tmp = BEST_OUT + ".tmp"
try:
    with open(best_net, "rb") as src, open(best_tmp, "wb") as dst:
        shutil.copyfileobj(src, dst)
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(best_tmp, BEST_OUT)
except BaseException:
    if os.path.exists(best_tmp):
        try:
            os.remove(best_tmp)
        except OSError:
            pass
    raise

final_json = os.path.join(WORK_DIR, "final_match.json")
json_tmp = final_json + ".tmp"
try:
    with open(json_tmp, "w") as f:
        json.dump({"winner": best_name, "winner_net": best_net,
                   "screening": [r[4] for r in results], "final": final_d}, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(json_tmp, final_json)
except BaseException:
    if os.path.exists(json_tmp):
        try:
            os.remove(json_tmp)
        except OSError:
            pass
    raise
print("Saved best student network to:", BEST_OUT)
"""),
    md("## 8. Download Trained Student NNUE, Teacher Checkpoint & Curves"),
    code("""
import os, zipfile
from google.colab import files

zip_path = "/content/jungle_alphazero_stockfish_artifacts.zip"
to_pack = [
    os.path.join(WORK_DIR, "net_student_best.nnue"),
    os.path.join(WORK_DIR, "final_match.json"),
    os.path.join(WORK_DIR, "teacher_curves.png"),
    os.path.join(WORK_DIR, "student_curves.png"),
    os.path.join(TEACHER_DIR, "best_teacher.pt"),
    os.path.join(TEACHER_DIR, "teacher_history.json"),
]
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in to_pack:
        if os.path.exists(p):
            z.write(p, os.path.basename(p))
            print("packed:", os.path.basename(p), f"({os.path.getsize(p)/1e6:.2f} MB)")

files.download(zip_path)
"""),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "name": "alphazero_stockfish_a100.ipynb"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(NOTEBOOK, f, indent=1)
    print(f"wrote {OUT} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
