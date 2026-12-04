#!/usr/bin/env python3
"""Generate the Colab notebook (colab/train_colab.ipynb).

The notebook is the whole "train on the A100" story in one file: it fetches
the project, uploads and unpacks the dataset, trains the network, exports it
to the engine's binary format, verifies that the PyTorch and C++ forward
passes agree and hands back a download.

Keeping it generated from a script (rather than hand-written JSON) means the
notebook can be regenerated when the training options change.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "colab", "train_colab.ipynb")


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.strip().splitlines(keepends=True)}


CELLS = [
    md("""
# Jungle Chess NNUE — train on Colab (A100)

This notebook trains the neural network on the MCTS self-play dataset and
exports it to the binary format the C++ engine reads.

**Before you run anything**

1. Runtime ▸ Change runtime type ▸ **A100 GPU**, then restart.
2. Run the cells below in order.  Cell 3 asks you for the dataset file.

The dataset is the only thing that crosses the network, and it is uploaded
once.  Training then happens entirely on the GPU.
"""),
    md("## 1. Environment"),
    code("""
# Colab already ships a CUDA build of PyTorch that matches the runtime's
# driver.  Only install one if the runtime has no GPU at all -- installing a
# different CUDA wheel can break the runtime.
import subprocess, sys

if subprocess.run(["nvidia-smi"], capture_output=True).returncode != 0:
    print("no GPU visible -- installing a CUDA build of torch")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch",
                    "--index-url", "https://download.pytorch.org/whl/cu121"], check=False)

import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("no CUDA device -- did you pick an A100 runtime?")
print("device:", torch.cuda.get_device_name(0))
print("memory: %.1f GB" % (torch.cuda.get_device_properties(0).total_memory / 1e9))
"""),
    md("## 2. Get the project"),
    code("""
import os, subprocess, sys

REPO_URL = "https://github.com/LearnForFun711/jungle-nnue.git"

def find_project():
    # Already inside the project (e.g. "Open in Colab" from the GitHub page).
    if os.path.isfile("train/train.py"):
        return os.getcwd()
    if os.path.isdir("jungle-nnue/train"):
        return os.path.abspath("jungle-nnue")
    return None

root = find_project()
if root is None:
    r = subprocess.run(["git", "clone", REPO_URL, "jungle-nnue"])
    if r.returncode != 0:
        raise SystemExit(
            "git clone failed -- if the repo is private, clone it manually and unzip it "
            "to /content/jungle-nnue instead.")
    root = os.path.abspath("jungle-nnue")

os.chdir(root)
print("project at", os.getcwd())
print("contents:", sorted(os.listdir("."))[:12])
"""),
    code("""
# Build the C++ engine.  It is used for the parity check at the end and for
# generating extra self-play data on the VM.
!make -C engine NATIVE=1 -j4
"""),
    md("""
## 3. Upload the dataset

Click the folder icon in the Colab file pane (or use the button in the cell
below) and choose **`jungle-dataset.tar.gz`** from your computer.

It is the only file you need to move.
"""),
    code("""
import os, glob, tarfile

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

shards = sorted(glob.glob(os.path.join(DATA_DIR, "**", "data.t*.bin"), recursive=True))
archives = sorted(glob.glob(os.path.join(DATA_DIR, "*.tar.gz"))) + \\
           sorted(glob.glob(os.path.join(DATA_DIR, "*.tgz"))) + \\
           sorted(glob.glob("/content/*.tar.gz")) + \\
           sorted(glob.glob("/content/*.tgz")) + \\
           sorted(glob.glob("*.tar.gz")) + \\
           sorted(glob.glob("*.tgz"))

if not shards and archives:
    for a in archives:
        print("unpacking", a)
        with tarfile.open(a) as tar:
            try:
                tar.extractall(DATA_DIR, filter="data")
            except TypeError:
                tar.extractall(DATA_DIR)
    shards = sorted(glob.glob(os.path.join(DATA_DIR, "**", "data.t*.bin"), recursive=True))

print("shards found:", len(shards))
total = sum(os.path.getsize(s) for s in shards)
print("total: %.1f MB  (~%.0fk positions)" % (total / 1e6, total / 68 / 1000))
for s in shards[:5]:
    print("  ", s, "%.1f MB" % (os.path.getsize(s) / 1e6))
if not shards:
    raise SystemExit(
        "No dataset found.\\n"
        "Upload jungle-dataset.tar.gz with the file pane (folder icon) into the "
        "'data' folder, or into the runtime root, then run this cell again.")
"""),
    md("""
### Or upload it right here

If you prefer not to use the file pane, the cell below opens a file chooser.
"""),
    code("""
# Uncomment and run this if you would rather upload with a file chooser than
# use the file pane.  Pick jungle-dataset.tar.gz.
#
# from google.colab import files
# uploaded = files.upload()
# for name in uploaded:
#     with tarfile.open(name) as tar:
#         tar.extractall(DATA_DIR)
# shards = sorted(glob.glob(os.path.join(DATA_DIR, "**", "data.t*.bin"), recursive=True))
# print("shards:", len(shards))
"""),
    md("""
## 4. Start the data generator in the background

The GPU is not the bottleneck -- generating the teacher's data is.  Colab gives
a couple of CPU cores, so this is much slower than a laptop, but it runs
*while* the GPU trains, and the trainer picks the new shards up as they
appear.

This cell starts it in the background and returns immediately.  Stop it with
the `pkill` line in the last cell.
"""),
    code("""
import os, subprocess, sys, time

SELFPLAY_MINUTES = int(os.environ.get("SELFPLAY_MINUTES", "480"))
os.makedirs("data/more", exist_ok=True)

# --nnue is deliberately not used here: at this point there is no trained
# network yet, so the teacher still uses the handcrafted leaf.  Once the
# first network exists, the cell at the end of this notebook restarts the
# generator with the network as the teacher's leaf -- that is the expert
# iteration loop, and it is what makes the teacher's data improve from one
# round to the next.
proc = subprocess.Popen(
    ["bash", "scripts/selfplay_loop.sh", str(SELFPLAY_MINUTES),
     "data/more/data", str(os.cpu_count() or 2)],
    stdout=open("selfplay.log", "w"), stderr=subprocess.STDOUT)
print("self-play started in the background (pid %d), log: selfplay.log" % proc.pid)
time.sleep(5)
print(open("selfplay.log").read()[-800:])
"""),
    md("""
## 5. Train a quick first network, and put it in the teacher

The teacher's values are what the network learns from, and they are only as
good as the evaluation the teacher searches with.  With the handcrafted
evaluation the teacher's value correlates with the result of the game by
about 0.14 -- barely better than nothing -- so the data it produces is
mostly a noisy version of "who won".  That is the real bottleneck of this
project, and no amount of GPU time fixes it.

A network is a much better leaf evaluation than the handcrafted one, so the
fix is to train a small network first, plug it into the teacher, and let the
generator spend the rest of the session producing data from it.  That is the
expert-iteration loop, and starting it half an hour into the session instead
of after it is worth a lot of data quality.

This cell trains a small network for `PRETRAIN_MINUTES` minutes (a couple of
dozen on an A100 is plenty -- it only has to be good enough to be a better
leaf), exports it, and restarts the generator with it as the teacher's leaf.
"""),
    code("""
import os, subprocess, sys, time

PRETRAIN_MINUTES = int(os.environ.get("PRETRAIN_MINUTES", "20"))
FIRST_NET = "/content/net-first.nnue"
os.makedirs("data/round1", exist_ok=True)

print("training the first network for %d minutes ..." % PRETRAIN_MINUTES)
!{sys.executable} train/train.py --data "data/**/*.bin" \\
    --out runs/first --budget-minutes {PRETRAIN_MINUTES} \\
    --batch 8192 --lr 2e-3 --ft-hidden 96 --hidden 48 --result-weight 0.25
!{sys.executable} train/export_nnue.py --checkpoint runs/first/best.pt \\
    --out {FIRST_NET}
print("first network written to", FIRST_NET)

# Restart the generator with the network as the teacher's leaf.
subprocess.run(["pkill", "-f", "selfplay_loop.sh"])
time.sleep(2)
os.makedirs("data/round1", exist_ok=True)
proc = subprocess.Popen(
    ["bash", "scripts/expert_iteration.sh", FIRST_NET, str(SELFPLAY_MINUTES),
     "data/round1/data"],
    stdout=open("round1.log", "w"), stderr=subprocess.STDOUT)
print("generator restarted with the network as the teacher's leaf (pid %d),"
      " log: round1.log" % proc.pid)
time.sleep(5)
print(open("round1.log").read()[-800:])
"""),
    md("""
## 5a. Put the teacher on the GPU

Everything up to here generated the teacher's data on the CPU, and the CPU is
the bottleneck: the teacher is an MCTS search, and every node it expands
needs the network evaluated once for every legal move.

The whole teacher can run on the GPU instead.  The legal moves come out of a
bitboard move generator -- one shift and a few masks per piece type -- the
search is the same MCTS the CPU runs, and the leaf evaluations of every game
in flight are evaluated together in one batch.

The numbers are the same numbers.  The GPU's forward pass is the engine's own
arithmetic, and the GPU's teacher has been checked against the CPU's teacher
value by value: on 300 positions the two agree to the last decimal.

This cell compiles the CUDA extension.  If it does not build -- a runtime
without a GPU, a driver that does not match the toolkit -- the notebook
carries on with the CPU generator and nothing else changes.
"""),
    code("""
import ctypes, glob, os, shutil, subprocess, sys, traceback, urllib.request

# --- make the clone current --------------------------------------------------
# A notebook clones the project, and a clone made before a fix is a clone
# that cannot build.  Fetching the tip of main and resetting to it always
# works, where "git pull" in a shallow clone sometimes does not.
try:
    subprocess.run(["git", "fetch", "--depth", "1", "origin", "main"],
                   capture_output=True, timeout=300)
    subprocess.run(["git", "reset", "--hard", "FETCH_HEAD"],
                   capture_output=True, timeout=120)
    print("git:", subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True).stdout.strip())
except Exception as exc:
    print("git sync failed:", exc)

# The engine was built in cell 2, before the clone was made current.  If
# the reset changed a source, rebuild it: the match at the end of the
# notebook has to run the current code, not the code that was cloned.
print(subprocess.run(["make", "-C", "engine", "NATIVE=1", "-j4"],
                     capture_output=True, text=True).stdout[-800:])

# --- get the GPU sources -----------------------------------------------------
# nvcc has a rule the plain C++ compiler does not: a function called from
# device code has to be a device function itself.  The move generator calls
# piece_type() and feature_index(), and if those are not marked for the
# device, nvcc rejects the file and the .cu never compiles.  The sources are
# fetched from GitHub so that a clone made before the fix cannot be the one
# that is built.
GPU_DIR = os.path.abspath(os.path.join("engine", "gpu"))
# The parity check and the auto-tuner in the next two cells live here.  They
# are imported once, in this cell, because a later cell that only calls them
# would otherwise fail with NameError as soon as the build succeeds.
sys.path.insert(0, GPU_DIR)
import gpu_selfplay  # noqa: E402

RAW = "https://raw.githubusercontent.com/LearnForFun711/jungle-nnue/main/engine/gpu/"
for name in ("jungle_gpu.h", "jungle_gpu.cuh", "jungle_mcts.cuh", "jungle_game.cuh",
             "jungle_gpu_common.cpp", "jungle_gpu_cuda.cu"):
    try:
        with urllib.request.urlopen(RAW + name, timeout=60) as response:
            data = response.read()
        with open(os.path.join(GPU_DIR, name), "wb") as f:
            f.write(data)
        print(f"  {name:24s} {len(data):7d} bytes")
    except Exception as exc:
        print(f"  {name:24s} could not fetch: {exc}")

# Colab does not set CUDA_HOME, and torch needs it.  Without it torch cannot
# find the CUDA runtime to link the extension against: the shared object is
# built without the runtime's path in it, and the import then fails with
# "cannot open shared object file", which says nothing about what is wrong.
if not os.environ.get("CUDA_HOME"):
    candidates = ["/usr/local/cuda"]
    try:
        candidates += sorted(
            [os.path.join("/usr/local", d) for d in os.listdir("/usr/local")
             if d.startswith("cuda-")], reverse=True)
    except OSError:
        pass
    for candidate in candidates:
        if os.path.isdir(candidate):
            os.environ["CUDA_HOME"] = candidate
            break
print("CUDA_HOME =", os.environ.get("CUDA_HOME"))

# torch's extension loader needs ninja, and does not say so when it is
# missing.
if shutil.which("ninja") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)

import torch
from torch.utils.cpp_extension import load

BUILD = "/content/jungle-gpu-build"
shutil.rmtree(BUILD, ignore_errors=True)      # no stale objects from a failed run
os.makedirs(BUILD, exist_ok=True)

# torch keeps a record, per process, of which extensions it has built and
# whether the sources have changed since.  If a build failed, that record
# still says the module is up to date: the next build is skipped, and the
# import then fails on a shared object that was never produced.  Clearing
# the record makes it build again.
try:
    from torch.utils.cpp_extension import JIT_EXTENSION_VERSIONER
    JIT_EXTENSION_VERSIONER.entries.clear()
    print("cleared torch's record of what it has already built")
except Exception as exc:
    print("could not clear torch's build record:", exc)

EXT = None
if not torch.cuda.is_available():
    print("no CUDA device -- the CPU teacher will be used")
else:
    try:
        EXT = load(
            name="jungle_gpu_selfplay",
            sources=[os.path.join(GPU_DIR, "jungle_gpu_cuda.cu"),
                     os.path.join(GPU_DIR, "jungle_gpu_common.cpp")],
            extra_cflags=["-O3", "-std=c++17"],
            # No --use_fast_math: the forward pass has to give the same
            # numbers as the engine's.
            extra_cuda_cflags=["-O3", "-lineinfo"],
            extra_include_paths=[GPU_DIR],
            build_directory=BUILD,
            verbose=True,
        )
    except Exception as exc:
        # The compiler's message is inside the exception, not in the one line
        # the traceback ends with.
        print("=" * 30, "THE BUILD FAILED")
        print(str(exc)[:12000])
        cause = exc.__cause__
        while cause is not None:
            print("=" * 30, "CAUSE")
            print(str(cause)[:12000])
            cause = cause.__cause__
        traceback.print_exc()

    if EXT is None:
        # The shared object may have been built but would not load, because
        # the CUDA runtime is not on the loader's search path.  Loading the
        # runtime by its full path first puts it in the process for good.
        cuda_lib = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "lib64")
        for lib in ("libcudart.so.12", "libcudart.so.11.0", "libcudart.so"):
            path = os.path.join(cuda_lib, lib)
            if os.path.exists(path):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                    print("preloaded", path)
                except OSError as exc:
                    print("could not preload", path, exc)

        for so in glob.glob(os.path.join(BUILD, "*.so")):
            import importlib.util
            module_name = os.path.basename(so).split(".")[0]
            try:
                spec = importlib.util.spec_from_file_location(module_name, so)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                EXT = module
                print("the extension was loaded directly from", so)
                break
            except Exception as exc:
                print("could not load", so, exc)

    if EXT is None:
        for path in (glob.glob(os.path.join(BUILD, "*.log"))
                     + [os.path.join(BUILD, ".ninja_log")]):
            if os.path.exists(path):
                print("=" * 30, path)
                with open(path, errors="replace") as f:
                    print(f.read()[-4000:])

print("GPU teacher:", "ready" if EXT is not None else "not available")
"""),
    md("""
## 5b. Does the GPU agree with the engine?

A GPU teacher that computes something else would be worse than no GPU
teacher, so this is checked before any data is generated.

The check compares the GPU's forward pass with the engine's, on positions
that came out of real games played with the engine's own rules.  The engine's
forward pass is the one the network was trained against, so if the two agree
here, the GPU teacher is computing the values the CPU teacher computes.
"""),
    code("""
if EXT is not None:
    worst = gpu_selfplay.check_parity(EXT, "/content/net-first.nnue", positions=20000)
    if worst is not None and worst > 1e-4:
        print("the GPU does not agree with the engine -- not using it")
        EXT = None
"""),
    md("""
## 5c. How many games should be in flight?

The generator runs many games at once and batches their leaf evaluations, so
the number of games in flight is the one number that decides how fast the
data comes out.

It is not a matter of taste, and it is not written down anywhere:

  * the **memory model** says how many games fit in the card's video memory.
    Each game's tree lives on the GPU, and a 40 GB card holds far more of
    them than a 16 GB one.
  * the **measured curve** says how many games the chip can actually keep
    busy.  That is usually fewer than fit: the games finish at different
    times, and a batch has to wait for the slowest lane in the warp.

The cell below measures both, prints the table it measured, and works out the
number to use.  Nothing else in this notebook hard-codes it.
"""),
    code("""
import json

GPU_GAMES = 0
if EXT is not None:
    plan = gpu_selfplay.autotune(EXT, "/content/net-first.nnue", budget_gb=40.0, sims=800)
    if plan:
        GPU_GAMES = int(plan["chosen_games"])
print("games in flight:", GPU_GAMES)
"""),
    md("""
## 5d. Generate the data on the GPU

This starts the GPU generator in the background.  It writes one shard per
round, so the trainer below picks the new data up as it appears, and the
loop can be stopped at any time without losing anything.

The CPU generator that has been running since cell 4 is stopped: the GPU
teacher produces the same records far faster, and its values are the ones
that measured best.  The scale matters: the network's value is used at an
eighth of the engine's scale, because at the engine's own scale the value
is clipped most of the way and the teacher's values stop being
discriminative -- the correlation with the result of the game falls from
0.236 to 0.150.
"""),
    code("""
import os, subprocess, sys, time

if EXT is not None and GPU_GAMES > 0:
    # The GPU generator is faster and its values are better, so the CPU one
    # can stop.
    subprocess.run(["pkill", "-f", "selfplay_loop.sh"])
    subprocess.run(["pkill", "-f", "expert_iteration.sh"])
    time.sleep(2)
    os.makedirs("data/gpu", exist_ok=True)
    proc = subprocess.Popen(
        ["bash", "scripts/gpu_selfplay_loop.sh", "/content/net-first.nnue",
         str(SELFPLAY_MINUTES), "data/gpu/data", str(GPU_GAMES)],
        stdout=open("gpu_selfplay.log", "w"), stderr=subprocess.STDOUT)
    print("GPU generator started (pid %d), log: gpu_selfplay.log" % proc.pid)
    time.sleep(60)
    print(open("gpu_selfplay.log").read()[-2000:])
else:
    print("no GPU teacher: the CPU generator keeps running")
"""),
    md("""
## 5e. Did the teacher's values actually get better?

This is the measurement that decides whether the expert-iteration loop is
worth anything, and it is worth looking at before spending eight hours.

Every position in a shard carries the value the teacher gave it and the result
of the game it came from.  The correlation between the two is the teacher's
quality.  Measured on the uploaded data -- generated by the handcrafted
teacher -- it is about **0.15**.  The cell below measures it again on the data
the generator has been writing since the network went in.

A number that goes *up* means the loop is working: the values the network will
be trained on are more informative than the ones it was trained on.
"""),
    code("""
import glob, os, subprocess, sys

def teacher_quality(pattern, label):
    shards = sorted(glob.glob(pattern))
    if not shards:
        print(f"{label}: no shards yet")
        return None
    cmd = [sys.executable, "scripts/eval_teacher_quality.py",
           "--data", pattern, "--positions", "400000"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stdout[-800:], out.stderr[-800:])
        return None
    print(f"--- {label} ({len(shards)} shards) ---")
    print(out.stdout)
    return out.stdout

teacher_quality("data/data.t*.bin", "uploaded data (handcrafted teacher)")
teacher_quality("data/more/data.t*.bin", "round 0 (handcrafted teacher)")
teacher_quality("data/round1/data.t*.bin", "round 1 (network in the teacher, CPU)")
teacher_quality("data/gpu/data.t*.bin", "round 1 (network in the teacher, GPU)")
"""),
    md("""
## 6. Train -- eight hours of it

The whole training budget is one number.  `train/train_budget.py` splits it
across several network shapes; each run gets a slice, trains on whatever data
is on disk at that moment (so the shards the background generator is writing
get picked up), and exports its network.

| flag | meaning |
|---|---|
| `--minutes` | the total wall-clock budget |
| `--configs` | comma separated `ft_hidden:hidden:result_weight` |
| `--batch` | positions per step (8192 is a good default on an A100) |
| `--lr` | peak learning rate |

The learning-rate schedule is re-aimed at the budget after every epoch, so
the rate decays across the whole eight hours instead of stopping part-way
through a schedule sized for fewer epochs.

Note that the network with the lowest validation loss is not automatically
the strongest one: a wider network evaluates more accurately but also more
slowly, and at a fixed clock the slower engine searches less deeply.  Every
candidate is exported so they can be compared by playing strength.

**Which candidate is exported as `net.nnue` matters, and the rule is not the
one you would guess.**  The validation loss cannot be compared between
configurations that use different `result_weight`s, because the target is

    (1 - w) * teacher_value + w * game_result

and the game result is a step function at the end of the game: no network can
predict it from a single position, so every extra weight on it raises the
MSE floor of a *perfect* network.  Measured on this dataset the target
variance is 0.034 at w=0.00, 0.048 at w=0.25, 0.102 at w=0.50 and 0.198 at
w=0.75 -- so "the lowest validation loss" is always the *smallest* w, i.e.
the candidate that imitates the teacher most closely.  The teacher is a
ceiling, so that rule systematically ships the weakest network.

The selection is therefore made on the **correlation with the game outcome**,
which is measured on the same validation positions for every candidate and
does not depend on the target blend.  That is the number that tracks playing
strength, and it is what `--select-by corr` uses.
"""),
    code("""
import os, sys, time

BUDGET_MINUTES = int(os.environ.get("BUDGET_MINUTES", "480"))   # eight hours
# The result weight is the third number.  The low end is deliberately not
# below 0.50: a network trained mostly on the teacher's values converges to
# the teacher, and a copy of the teacher is not stronger than the teacher.
# The match before the download is still the final arbiter.
CONFIGS        = os.environ.get("CONFIGS", "96:48:0.50,96:48:0.75,96:48:0.90,128:64:0.75,256:128:0.75")
BATCH          = int(os.environ.get("BATCH", "8192"))
LR             = float(os.environ.get("LR", "2e-3"))

print(f"budget={BUDGET_MINUTES} min  configs={CONFIGS}  batch={BATCH}  lr={LR}")
t0 = time.time()
!{sys.executable} train/train_budget.py --data "data/**/*.bin" \\
    --out runs/budget --minutes {BUDGET_MINUTES} --configs "{CONFIGS}" \\
    --batch {BATCH} --lr {LR} --best-out /content/net.nnue --select-by corr
print("training took %.1f minutes" % ((time.time() - t0) / 60))
"""),
    md("""
## 7. The learning curve

Two curves per configuration, and the second one is the one that matters.

The **validation loss** is how well the network predicts the training
target.  The **correlation with the game outcome** is how well it predicts
*who won the game* -- the thing a value function is actually for.  A
network can have a falling validation loss and a falling correlation at the
same time, and only one of them is playing strength.

The curves are for the held-out positions, so they are not the numbers the
network was fitted to.  The horizontal axis is the epoch and the label says
how long the run had been going, because the runs are cut by the clock
rather than by the epoch count.
"""),
    code("""
import glob, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

runs = sorted(glob.glob("runs/budget/*/history.json"))
print("runs with a curve:", len(runs))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for path in runs:
    name = os.path.basename(os.path.dirname(path))
    try:
        h = json.load(open(path))
    except Exception as exc:
        print("  ", name, "unreadable:", exc)
        continue
    curve = h.get("curve") or []
    if not curve:
        print("  ", name, "has no curve")
        continue
    epochs = [c["epoch"] for c in curve]
    loss = [c["val_loss"] for c in curve]
    corr = [c.get("corr", 0.0) for c in curve]
    minutes = curve[-1].get("minutes", 0.0)
    label = f"{name}  ({minutes:.0f} min)"
    axes[0].plot(epochs, loss, marker=".", label=label)
    axes[1].plot(epochs, corr, marker=".", label=label)
    best = max(corr) if corr else 0.0
    print(f"  {name}: best val_loss {min(loss):.6f}  best corr(outcome) {best:+.4f}")

axes[0].set_xlabel("epoch")
axes[0].set_ylabel("validation loss")
axes[0].set_title("Validation loss (lower is better)")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("correlation with the game outcome")
axes[1].set_title("Playing strength (higher is better)")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("/content/learning-curve.png", dpi=120)
print("wrote /content/learning-curve.png")
try:
    from IPython.display import Image, display
    display(Image(filename="/content/learning-curve.png"))
except Exception:
    pass
"""),
    md("""
## 8. Export the candidates

The exported file holds the int8 weights, the per-layer scales and biases,
and the architecture metadata.  The C++ engine reads it directly.
"""),
    code("""
import glob, os, shutil

# Every candidate.  Two per configuration, because they answer different
# questions:
#
#   <name>.nnue      -- the checkpoint with the lowest validation loss, i.e.
#                       the best imitation of the training target.
#   <name>-corr.nnue -- the checkpoint with the highest correlation with the
#                       game outcome, i.e. the best *player*.
#
# Within one configuration the two are usually the same epoch.  Across
# configurations, and even within one, they are not always: a network can
# have a falling validation loss and a falling correlation at the same time,
# and only the second one is playing strength.  The candidates that go into
# the match below are the corr ones, because the match is what decides.
os.makedirs("/content/candidates", exist_ok=True)
for net in sorted(glob.glob("runs/budget/*/net-corr.nnue")):
    name = os.path.basename(os.path.dirname(net))
    shutil.copyfile(net, os.path.join("/content/candidates", name + ".nnue"))
    print("candidate:", net)

# The best-imitation checkpoints are kept as well, with a different name, so
# that the two can be compared by playing strength if wanted.
for net in sorted(glob.glob("runs/budget/*/net.nnue")):
    name = os.path.basename(os.path.dirname(net))
    shutil.copyfile(net, os.path.join("/content/candidates", name + "-imitation.nnue"))
    print("candidate (by validation loss):", net)

print()
print("best net:", "/content/net.nnue",
      "%.2f MB" % (os.path.getsize("/content/net.nnue") / 1e6) if os.path.exists("/content/net.nnue") else "MISSING")
"""),
    md("""
## 9. Pick the strongest candidate -- by playing strength

A lower validation loss does not mean a stronger engine.  A wider network
evaluates more accurately but also more slowly, and at a fixed clock the
slower engine searches less deeply, so the network with the best loss can
easily be the weaker player.

So the candidates play.  Each one plays the handcrafted engine, which is
the baseline the whole project has to beat, and the scores are printed.
The winner is copied to `/content/net-strongest.nnue` and replaces
`/content/net.nnue`.

The clock is short on purpose: a long match would take longer than the
training did.  What is being measured here is which candidate to take
forward, not the final acceptance number.
"""),
    code("""
import glob, json, os, shutil, subprocess

MATCH_GAMES = int(os.environ.get("MATCH_GAMES", "60"))
MATCH_TIME = float(os.environ.get("MATCH_TIME", "0.25"))
FINAL_GAMES = int(os.environ.get("FINAL_GAMES", "300"))
FINAL_TIME = float(os.environ.get("FINAL_TIME", "0.5"))
KEEP = int(os.environ.get("KEEP", "3"))
THREADS = str(os.cpu_count() or 2)


def play(net, games, seconds):
    # One match, and its score.
    proc = subprocess.run(
        ["./engine/build/match", "--games", str(games),
         "--threads", THREADS, "--time", str(seconds),
         "--engine-a", f"ab:nnue={net}", "--engine-b", "ab"],
        capture_output=True, text=True)
    try:
        return json.loads(proc.stdout)
    except Exception:
        print(proc.stdout[-500:], proc.stderr[-500:])
        return None


def corr_of(name):
    # The correlation with the game outcome that the training run measured for
    # this candidate.  It is free (the training loop already computed it) and
    # it is the metric that tracks playing strength, so it is printed next to
    # the match score.
    stem = name[:-5] if name.endswith(".nnue") else name
    for candidate_stem in (stem, stem.replace("-imitation", "")):
        for path in glob.glob("runs/budget/*/history.json"):
            if os.path.basename(os.path.dirname(path)) == candidate_stem:
                try:
                    return json.load(open(path)).get("best_corr")
                except Exception:
                    return None
    return None


# First round: every candidate, a short match.  This is only a filter --
# sixty games cannot tell two close candidates apart, and picking the winner
# of it means picking a coin toss.  A network that lost the coin toss here
# can still be the strongest one.
results = []
for net in sorted(glob.glob("/content/candidates/*.nnue")):
    name = os.path.basename(net)
    print(f"\\n=== {name} vs the handcrafted engine "
          f"({MATCH_GAMES} games at {MATCH_TIME}s/move) ===", flush=True)
    d = play(net, MATCH_GAMES, MATCH_TIME)
    if d is None:
        continue
    score = d["score_a"]
    c = corr_of(name)
    ctxt = f"   corr(outcome) {c:+.4f}" if c is not None else ""
    print(f"    {d['a_wins']} W / {d['b_wins']} L / {d['draws']} D   "
          f"score {score:.3f}   Elo {d['elo_a']:+.1f}   "
          f"decisive {d.get('decisive_score_a', float('nan')):.3f}{ctxt}")
    results.append((score, name, net))

if results:
    results.sort(reverse=True)
    print("\\n=== the candidates, strongest first (the short match) ===")
    for score, name, net in results:
        c = corr_of(name)
        ctxt = f"   corr {c:+.4f}" if c is not None else ""
        print(f"    {score:.3f}  {name}{ctxt}")

    # Second round: the best few, a much longer match.  This is the one that
    # decides.
    finalists = results[:max(1, KEEP)]
    if len(finalists) > 1:
        print(f"\\n=== the final, over {FINAL_GAMES} games at {FINAL_TIME}s/move ===")
        finals = []
        for score, name, net in finalists:
            d = play(net, FINAL_GAMES, FINAL_TIME)
            if d is None:
                finals.append((score, name, net))
                continue
            print(f"    {name:28s} {d['a_wins']:3d} W / {d['b_wins']:3d} L / "
                  f"{d['draws']:3d} D   score {d['score_a']:.3f}   "
                  f"Elo {d['elo_a']:+.1f}   "
                  f"95% CI {d['score_ci95'][0]:.3f}..{d['score_ci95'][1]:.3f}")
            finals.append((d["score_a"], name, net))
        finals.sort(reverse=True)
        results = finals

    print("\\n=== the candidates, strongest first ===")
    for score, name, net in results:
        c = corr_of(name)
        ctxt = f"   corr {c:+.4f}" if c is not None else ""
        print(f"    {score:.3f}  {name}{ctxt}")
    best = results[0]
    shutil.copyfile(best[2], "/content/net-strongest.nnue")
    shutil.copyfile(best[2], "/content/net.nnue")
    print(f"\\nstrongest: {best[1]}  ->  /content/net-strongest.nnue")
    with open("/content/strength.json", "w") as f:
        json.dump([{"name": n, "score": sc, "corr": corr_of(n)}
                   for sc, n, _ in results], f, indent=2)
else:
    print("no candidates were measured")
"""),
    md("""
## 10. Verify

This proves that the PyTorch forward pass and the C++ inference produce
identical values, so the engine plays exactly the network that was trained.
It should print `PASS`.
"""),
    code("""
import glob, os
for ck in sorted(glob.glob("runs/budget/*/best*.pt")):
    print("==", ck)
    # verify_nnue exports this checkpoint to build/verify.nnue and compares
    # it with the C++ inference; nnue_check then checks the same binary.
    os.system(f"python3 scripts/verify_nnue.py --checkpoint {ck} --net build/verify.nnue --positions 200")
    os.system(f"./engine/build/nnue_check build/verify.nnue 5 60")
"""),
    md("""
## 11. Download the network

`net.nnue` is about 300 KB.  Put it in the project's `net.nnue` and you can
run the match locally:

```bash
cd engine
./build/match --games 400 --time 1.0 --engine-a "ab:nnue=../net.nnue" --engine-b ab
```
"""),
    code("""
import shutil, zipfile, os, glob
from google.colab import files

# The best network ...
files.download("/content/net.nnue")

# The learning curve ...
if os.path.exists("/content/learning-curve.png"):
    files.download("/content/learning-curve.png")

# How each candidate scored, so the choice can be looked at afterwards.
if os.path.exists("/content/strength.json"):
    files.download("/content/strength.json")

# ... every candidate, in one archive, so the strongest one can be chosen by
# playing strength rather than by validation loss.
zip_path = "/content/candidates.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob("/content/candidates/*.nnue"):
        z.write(f, os.path.basename(f))
    for f in ("/content/net-strongest.nnue", "/content/learning-curve.png",
              "/content/strength.json"):
        if os.path.exists(f):
            z.write(f, os.path.basename(f))
files.download(zip_path)
"""),
    md("""
## 12. (Optional) Take the data with you

The shards the background generators produced are worth keeping: they are
teacher data for the *next* iteration.  The cell below stops every generator
and packs the shards from all the rounds.
"""),
    code("""
import glob, os, subprocess, tarfile

# Stop every generator the notebook may have started, not just the first
# one: the CPU generator, the expert-iteration generator and the GPU one.
for pattern in ("selfplay_loop.sh", "expert_iteration.sh",
                "gpu_selfplay_loop.sh", "engine/gpu/gpu_selfplay.py",
                "engine/build/selfplay"):
    subprocess.run(["pkill", "-f", pattern])

# Every dataset the background generators wrote, not just the first round:
# data/more (handcrafted teacher), data/round1 (network teacher, CPU) and
# data/gpu (network teacher, GPU).  The uploaded shards are already on your
# machine, so they are not packed again.
patterns = ("data/more/data.t*.bin", "data/round1/data.t*.bin",
            "data/gpu/data.t*.bin")
shards = sorted({s for pattern in patterns for s in glob.glob(pattern)})
print("new shards:", len(shards),
      "%.1f MB" % (sum(os.path.getsize(s) for s in shards) / 1e6))
if shards:
    archive = "/content/jungle-dataset-extra.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        # Keep the round directory in the archive name: every round writes
        # data.t0.bin, and flattening them would lose all but one.
        for s in shards:
            tar.add(s, arcname=os.path.relpath(s, "data"))
    print("packed", archive)
    from google.colab import files
    files.download(archive)
"""),
    md("""
## 13. (Optional) Start the expert-iteration round

This is the self-play reinforcement loop.  The network you have just trained
becomes the MCTS teacher's leaf evaluation, so the teacher's values are now
the network's values plus a search on top of them, the data generated from
them is better than the data the network was trained on, and the next
network trained on that data is better than this one.

The ground truth that keeps the loop honest is the *result of the game*, not
the teacher's value: the teacher's value is a noisy estimate of a position's
value, and if the teacher's leaf is the network then the teacher's value
starts chasing its own tail.  The result of the game does not.  That is why
the training target blends the two (`--result-weight`).

Run this cell to generate the next round's data.  It runs in the background
for `ROUND2_MINUTES` minutes; the shards appear under `data/round2/`.
"""),
    code("""
import os, subprocess, time

ROUND2_MINUTES = int(os.environ.get("ROUND2_MINUTES", "480"))
NET = "/content/net.nnue"

if not os.path.exists(NET):
    raise SystemExit("no trained network at %s -- run the training cell first" % NET)

os.makedirs("data/round2", exist_ok=True)
proc = subprocess.Popen(
    ["bash", "scripts/expert_iteration.sh", NET, str(ROUND2_MINUTES),
     "data/round2/data"],
    stdout=open("round2.log", "w"), stderr=subprocess.STDOUT)
print("expert iteration started (pid %d), log: round2.log" % proc.pid)
time.sleep(5)
print(open("round2.log").read()[-800:])
"""),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "name": "train_colab.ipynb"},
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
