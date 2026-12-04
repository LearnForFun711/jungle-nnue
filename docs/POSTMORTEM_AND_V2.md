# Root-Cause Post-Mortem & V2 Architecture (AlphaZero RL Teacher → Stockfish NNUE v4 Student)

## 1. Why the Previous Model Could Not Beat the Handcrafted Engine

A forensic audit of `jungle-nnue` (`main` @ `8070387`) uncovered **three independent layers of fatal bugs** — any one of which alone prevented the neural engine from beating the handcrafted engine:

### A. Teacher & MCTS Bugs (No Real RL Policy+Value Teacher)
1. **No neural Policy+Value Teacher**: The previous pipeline never built an AlphaZero/KataGo-style Policy+Value network. It used a tiny value-only NNUE (`96/48`) inside MCTS with hardcoded heuristic priors (`move_prior()`). Without a learned policy head, value-only distillation hits a fixed point.
2. **Unnormalized PUCT priors (`engine/src/mcts.hpp`, `engine/gpu/jungle_mcts.cuh`)**: `move_prior()` returned raw scores in `[1, 60]` instead of probabilities summing to `1.0`. Inside PUCT (`Q + c_puct * P * sqrt(N) / (1 + n)`), `U` was 30x–600x larger than `Q ∈ [-1, 1]`, so MCTS ignored value estimates and blindly followed the crude heuristic.
3. **Broken Dirichlet noise**: Child `k` received the cumulative sum of `k` Gamma draws (`0` for child 0, monotonically growing with `k`, never normalized), giving the worst-ordered moves massive noise and the best-ordered move zero noise.
4. **Mean-over-children leaf evaluation (`leaf_agg == 1`)**: Averaging all ~30 legal replies (including blunders that hang an Elephant or Lion) destroyed tactical minimax signal. Combined with the bugs above, **67.8% of all positions in `data/data.t0.bin` were 200-ply length-limit draws (`result = 0`)** and 82% of stored values lay in `[-0.2, +0.2]`.
5. **Broken in-tree & GPU repetition detection**: `parent.key == child.key` is always false (`stm` flips every ply), and `GameMem::history[300]` truncated 64-bit Zobrist keys to `uint32_t` before comparing against 64-bit `uint64_t` keys.
6. **GPU CUDA kernel bugs (`engine/gpu/jungle_gpu_cuda.cu`)**:
   - `game_index += 32` caused threads across warps/blocks to steal and overwrite active games (`gridDim.x * blockDim.x` stride required).
   - `nnue_eval_batch` omitted `teacher_leaf_value()`, silently ignoring `leaf_scale` and `value_scale` on GPU.

### B. NNUE Training & Quantization Bugs
1. **All biases were frozen throughout training (`train/train.py`)**: `layer.bias` was omitted from `AdamW`'s `param_groups`. Direct inspection of `net/net.nnue` and `net/net-new.nnue` confirmed `ft.bias == h1.bias == h2.bias == 64.0000` (std `0.000000`) and `out.bias == 0.0000`.
2. **Position-level train/val leakage (`train/dataset.py`)**: Shuffling individual positions instead of complete games placed adjacent moves from the same game into both train and validation, inflating validation `corr(outcome)` to `+0.384` via trajectory memorization while actual playing strength was `-180` to `-269` Elo against the handcrafted engine.
3. **Not Stockfish's NNUE architecture or training loss**:
   - Legacy v3 ran `H1` and `H2` separately on each perspective (doubling MLP compute with zero cross-perspective hidden interaction until the final scalar dot product), used plain CReLU instead of SCReLU, and trained raw MSE on `[-1, 1]` with an unstable dynamic `log_gain` + `lr * max|W|` feedback scheme.

### C. Alpha-Beta Search & Match Harness Bugs
1. **Iterative deepening `alpha` never reset (`engine/src/search.hpp`)**: `alpha` was raised to `score` after depth `d` and carried into depth `d + 1` without resetting. Whenever depth 1 overestimated a move, every deeper search failed low and `best.move` stayed stuck on the depth-1 move for the entire time budget.
2. **Dead den-entry check in quiescence search (`search.hpp`)**: `if (!pos.board[m.to]) continue;` ran *before* checking `den_owner[m.to]`. Because the enemy den is always empty, 1-move wins at the horizon were invisible to quiescence search.
3. **Additional search/harness bugs**: Non-power-of-two TT mask (`entries = MB / 24`), missing TT mate-score ply adjustment, Red-biased quiet move ordering (`1000 - sq_row * 10` reversed for Black), `filter_banned` applied at all plies instead of root only, `move_is_legal()` rejecting all UP/LEFT moves, `game_check.cpp` missing `cfg.use_nnue = true`, and `match.cpp` playing 400 identical deterministic games from the start position without clearing TTs or randomizing openings.

---

## 2. New V2 Pipeline (Designed for Colab A100 40GB VRAM)

### Stage 1: AlphaZero / KataGo MCTS + RL Teacher (`teacher/` + `engine/src/teacher_mcts.hpp`)
- **Bijective 252-action space**: Every legal Jungle Chess move (including Tiger/Lion river jumps) maps 1-to-1 to `canonical_dir * 63 + canonical_from_sq ∈ [0, 251]`, verified across 15,000+ positions (`tmcts_verify_action_bijection`).
- **26-channel canonical STM representation** + **Squeeze-and-Excitation ResNet (`JungleTeacherNet`)** with:
  - Spatial `(4, 9, 7)` Policy Head (masked cross-entropy on full-search moves)
  - 3-class **WDL Value Head** (`Win / Draw / Loss` cross-entropy)
  - **KataGo final-game score-margin auxiliary head** (gives dense material/tactical credit assignment even on early draws!)
- **Multi-threaded C++ Batched MCTS (`libteacher_mcts.so`)** paired with batched **BF16/TF32 PyTorch GPU inference**:
  - Softmax-normalized neural policy priors, true Gamma-normalized Dirichlet root noise, FPU reduction, multi-leaf virtual-loss batching (up to 1024 leaves/batch on A100 40GB), KataGo playout cap randomization, exact 3-fold repetition tracking (game history + tree ancestors), and O(1) immediate 1-move den-entry tactical solver.
  - Built-in paired-opening **Arena gating** and real-time **Teacher vs Handcrafted AB benchmark** every N iterations.

### Stage 2: Stockfish-Grade Distillation Data Generation (`teacher/generate_student_data.py`)
- Trained `best_teacher.pt` generates diverse games (`--random-plies 6`, `--random-move-prob 0.04`) into compact **72-byte `.jbin` shards** carrying board, stm, game result, Teacher WDL, high-precision search Q (`int16`), ply, and quiet/tactical/random flags.

### Stage 3: Stockfish NNUE v4 Student (`train/model_v4.py`, `train/train_student.py`, `engine/src/nnue.hpp`)
- **Architecture**: `(1008 → FT) × 2 → SCReLU → H1 → SCReLU → H2 → SCReLU → 1` + **direct Piece-Square Table (PSQT)** residual head (`(1008→256)×2→32→32→1` uses only ~17.5k MACs with incremental `int16` FT accumulators, `int8` hidden layers, and AVX2 / ARM NEON SIMD!).
- **Stockfish Training Method**:
  - **WDL sigmoid power-2.5 loss**: `mean(|sigmoid(eval_cp / 400) - wdl_target|^2.5)` blending Teacher WDL and game outcome.
  - **Quiet-position filtering**, **strict game-level train/val split**, **exact horizontal mirror augmentation (2x data)**, **Stockfish weight clipping**, **EMA**, and mandatory **all-parameter optimizer + gradient self-checks**.
  - **Bit-exact C++ ↔ PyTorch integer parity** (`verify_nnue.py`) and **exact incremental accumulator + PSQT parity** (`nnue_check`).

### Quick Start on Colab A100 (40GB VRAM)
Open `colab/alphazero_stockfish_a100.ipynb` (generated by `scripts/make_colab_a100_notebook.py`) on an A100 runtime and run Sections 1–8 in order.
