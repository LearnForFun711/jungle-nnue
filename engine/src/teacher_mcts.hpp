// teacher_mcts.hpp -- High-throughput C++ Batched AlphaZero/KataGo MCTS engine
// for training the Policy+Value+WDL RL Teacher Model on Colab A100 GPUs.
//
// Design:
//   * Runs N concurrent games in parallel on CPU threads while batching all
//     neural network leaf evaluations into a single contiguous tensor for
//     PyTorch GPU inference (BF16/TF32 on A100, or MPS/CPU locally).
//   * Canonical 26-channel (26 x 9 x 7) observation from the side-to-move's
//     perspective, matching teacher/model.py.
//   * Exact bijective 252-action space: action = canonical_dir * 63 + canonical_sq.
//   * Proper AlphaZero/KataGo MCTS:
//       - Softmax-normalized neural policy priors over legal moves only
//       - True Gamma-normalized Dirichlet(alpha) root noise
//       - First Play Urgency (FPU) reduction for unvisited children
//       - Virtual loss multi-leaf batching per game
//       - Exact 3-fold repetition detection (game history + in-tree ancestors)
//       - Immediate 1-move den-entry tactical solver
//       - KataGo playout cap randomization (full vs fast searches)
//   * Supports three modes behind one engine:
//       mode 0: Self-play (Teacher vs itself) + training sample generation
//       mode 1: Paired-opening Arena (Teacher A vs Teacher B)
//       mode 2: Paired-opening Benchmark (Teacher vs Handcrafted C++ Alpha-Beta)
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "eval.hpp"
#include "jungle.hpp"
#include "search.hpp"

namespace jungle {

constexpr int OBS_CHANNELS = 26;
constexpr int OBS_SIZE     = OBS_CHANNELS * NUM_SQ;  // 1638
constexpr int MAX_TREE_DEPTH = 128;

// ---------------------------------------------------------------------------
// Configuration & Sample POD structs (shared with C ABI / Python ctypes)
// ---------------------------------------------------------------------------

struct TeacherConfig {
    int32_t  num_slots         = 64;
    int32_t  total_games       = 256;
    int32_t  full_sims         = 400;
    int32_t  fast_sims         = 80;
    float    full_search_prob  = 0.25f;
    int32_t  leaves_per_game   = 1;
    float    c_puct            = 1.5f;
    float    fpu_reduction     = 0.25f;
    float    virtual_loss      = 1.0f;
    float    dirichlet_alpha   = 0.30f;
    float    dirichlet_eps     = 0.25f;
    float    temp_init         = 1.0f;
    int32_t  temp_moves        = 20;
    float    temp_final        = 0.0f;
    int32_t  random_plies      = 0;
    float    random_move_prob  = 0.0f;
    int32_t  max_ply           = 200;
    int32_t  resign_enabled    = 0;
    float    resign_threshold  = -0.95f;
    float    resign_check_frac = 0.10f;
    int32_t  mode              = 0;      // 0=selfplay, 1=arena, 2=vs_handcrafted
    double   ab_time_limit     = 0.05;
    uint64_t ab_node_limit     = 0;
    int32_t  num_threads       = 4;
    uint64_t seed              = 12345;
};

struct TeacherSample {
    uint8_t  board[NUM_SQ];
    uint8_t  stm;
    uint16_t ply;
    uint8_t  rep_count;
    int8_t   game_result;     // -1, 0, +1 from stm's perspective
    uint8_t  end_cause;       // 0=den, 1=no_moves, 2=rep, 3=len, 4=resign
    uint8_t  flags;           // bit0=record_policy, bit1=is_tactical, bit2=is_random_move
    uint8_t  pad[2];
    float    root_q;
    float    root_wdl[3];     // (win, draw, loss) from stm's view
    float    aux_material;    // KataGo-style final-game score/material margin in [-1, 1] from stm's view
    float    policy[NUM_ACTIONS];
};

struct TeacherStats {
    int32_t games_completed;
    int32_t a_wins;           // mode 0: Red wins; mode 1/2: Net 0 (A) wins
    int32_t b_wins;           // mode 0: Black wins; mode 1/2: Net 1 / AB (B) wins
    int32_t draws;
    int32_t end_den;
    int32_t end_no_moves;
    int32_t end_repetition;
    int32_t end_length;
    int32_t end_resign;
    int32_t false_resign_games;
    int32_t resign_checked_games;
    int32_t total_plies;
    int64_t total_evals;
    int32_t samples_available;
};

// ---------------------------------------------------------------------------
// Canonical Observation & Legal Move Mask
// ---------------------------------------------------------------------------

inline float compute_aux_material(const Position& pos) {
    int diff = 0;
    for (int s = 0; s < NUM_SQ; ++s) {
        const int p = pos.board[s];
        if (!p) continue;
        const int v = VALUE[piece_type(p)];
        if (piece_color(p) == pos.stm) diff += v;
        else diff -= v;
    }
    const float norm = float(diff) / 4200.0f;
    return std::max(-1.0f, std::min(1.0f, norm));
}

inline void encode_observation(const Position& pos, int rep_count, int max_ply,
                               float* out) {
    std::memset(out, 0, size_t(OBS_SIZE) * sizeof(float));
    const Terrain& T = terrain();
    const int stm = pos.stm;
    const int opp = opposite_color(stm);

    for (int s = 0; s < NUM_SQ; ++s) {
        const int cs = canonical_sq(s, stm);
        const int p = pos.board[s];
        if (p) {
            const int t = piece_type(p) - 1;  // 0..7
            const bool own = (piece_color(p) == stm);
            const int ch = own ? t : (8 + t);
            out[ch * NUM_SQ + cs] = 1.0f;
            if (own && T.trap_owner[s] == opp)       out[23 * NUM_SQ + cs] = 1.0f;
            else if (!own && T.trap_owner[s] == stm) out[24 * NUM_SQ + cs] = 1.0f;
        }
        if (T.river[cs]) out[16 * NUM_SQ + cs] = 1.0f;
    }

    // Canonical traps & dens (always fixed in STM orientation):
    // Own traps: (8,2)=58, (8,4)=60, (7,3)=52; Own den: (8,3)=59
    // Enemy traps: (0,2)=2, (0,4)=4, (1,3)=10; Enemy den: (0,3)=3
    out[17 * NUM_SQ + 58] = 1.0f;
    out[17 * NUM_SQ + 60] = 1.0f;
    out[17 * NUM_SQ + 52] = 1.0f;
    out[18 * NUM_SQ + 2]  = 1.0f;
    out[18 * NUM_SQ + 4]  = 1.0f;
    out[18 * NUM_SQ + 10] = 1.0f;
    out[19 * NUM_SQ + 59] = 1.0f;
    out[20 * NUM_SQ + 3]  = 1.0f;

    const float rep_val = (rep_count >= 2) ? 1.0f : (rep_count == 1 ? 0.5f : 0.0f);
    const float ply_val = std::min(1.0f, float(pos.ply) / float(std::max(1, max_ply)));
    // Channel 25: constant all-ones board plane (helps zero-padded 3x3 convs
    // detect board edges & corners without injecting spurious Red/Black bias).
    float* p21 = out + 21 * NUM_SQ;
    float* p22 = out + 22 * NUM_SQ;
    float* p25 = out + 25 * NUM_SQ;
    for (int i = 0; i < NUM_SQ; ++i) {
        p21[i] = rep_val;
        p22[i] = ply_val;
        p25[i] = 1.0f;
    }
}

inline int fill_legal_mask(const Position& pos, uint8_t* mask) {
    std::memset(mask, 0, NUM_ACTIONS);
    Move buf[128];
    const int n = generate_moves(pos, buf);
    for (int i = 0; i < n; ++i) {
        const int a = move_to_action(buf[i], pos.stm);
        mask[a] = 1;
    }
    return n;
}

inline Position make_paired_opening(uint64_t seed, int pair_idx, int random_plies,
                                    std::vector<uint64_t>& history) {
    Position pos;
    history.clear();
    history.push_back(pos.key);
    if (random_plies <= 0) return pos;
    std::mt19937_64 rng(seed ^ (uint64_t(pair_idx + 1) * 0x9E3779B97F4A7C15ULL));
    for (int p = 0; p < random_plies; ++p) {
        Move buf[128];
        const int n = generate_moves(pos, buf);
        if (n == 0) break;
        Move safe[128];
        int ns = 0;
        for (int i = 0; i < n; ++i) {
            if (terrain().den_owner[buf[i].to] != opposite_color(pos.stm))
                safe[ns++] = buf[i];
        }
        if (ns == 0) break;
        make_move(pos, safe[rng() % ns]);
        history.push_back(pos.key);
    }
    pos.ply = 0;
    return pos;
}

// ---------------------------------------------------------------------------
// Batched Multi-Game MCTS Runner
// ---------------------------------------------------------------------------

// Persistent low-overhead thread pool so hot collect/advance batches never
// pay repeated OS pthread create/join overhead (thousands of calls per iter).
class SlotThreadPool {
public:
    explicit SlotThreadPool(int nthreads) {
        const int workers = std::max(0, nthreads - 1);
        threads_.reserve(workers);
        for (int i = 0; i < workers; ++i) {
            threads_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~SlotThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& th : threads_) th.join();
    }

    SlotThreadPool(const SlotThreadPool&) = delete;
    SlotThreadPool& operator=(const SlotThreadPool&) = delete;

    template <typename Fn>
    void parallel_for(int count, Fn&& fn) {
        if (count <= 0) return;
        if (threads_.empty() || count == 1) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        std::function<void(int)> wrapper(fn);
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = &wrapper;
            total_ = count;
            cursor_.store(0, std::memory_order_relaxed);
            remaining_workers_ = int(threads_.size());
            ++gen_;
        }
        cv_start_.notify_all();
        drain();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return remaining_workers_ == 0; });
        task_ = nullptr;
    }

private:
    void drain() {
        while (true) {
            const int idx = cursor_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total_) break;
            (*task_)(idx);
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_start_.wait(lk, [&]() { return gen_ != my_gen; });
            if (stop_) return;
            my_gen = gen_;
            lk.unlock();
            drain();
            lk.lock();
            if (--remaining_workers_ == 0) {
                cv_done_.notify_one();
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    bool stop_ = false;
    int remaining_workers_ = 0;
    int total_ = 0;
    std::atomic<int> cursor_{0};
    std::function<void(int)>* task_ = nullptr;
};

class TeacherBatchRunner {
public:
    explicit TeacherBatchRunner(const TeacherConfig& cfg)
        : cfg_(cfg),
          pool_(std::max(1, std::min(cfg_.num_threads,
                std::max(1, std::min(cfg_.num_slots, std::max(1, cfg_.total_games)))))) {
        // Initialize static lookup tables on the main thread before worker use.
        (void)terrain();
        (void)zobrist();
        (void)eval_tables();

        const int nslots = std::max(1, std::min(cfg_.num_slots, std::max(1, cfg_.total_games)));
        slots_.resize(nslots);
        per_slot_.resize(nslots);
        const int want_leaves = std::max(1, cfg_.leaves_per_game);
        for (int i = 0; i < nslots; ++i) {
            slots_[i].slot_id = i;
            slots_[i].rng.seed(cfg_.seed ^ (uint64_t(i + 1) * 0xBF58476D1CE4E5B9ULL));
            per_slot_[i].reserve(want_leaves);
            if (cfg_.mode == 2) {
                Evaluator ev;  // handcrafted
                slots_[i].ab_searcher = std::make_unique<Searcher>(ev, 16);
            }
        }
        pool_.parallel_for(nslots, [&](int i) {
            start_next_game(slots_[i]);
        });
    }

    // Collect up to `max_batch` neural network leaf evaluation requests across
    // all active games.  Returns 0 only when all `total_games` have completed.
    int collect_evals(float* out_obs, uint8_t* out_mask, int32_t* out_net_ids,
                      int max_batch) {
        pending_.clear();
        const int nslots = int(slots_.size());

        pool_.parallel_for(nslots, [&](int s) {
            per_slot_[s].clear();
            step_slot_collect(slots_[s], per_slot_[s]);
        });

        // Pack all collected requests contiguously into the caller's buffers.
        // Iterate ALL slots (even after count == max_batch) so every overflow
        // request has its pending_eval and virtual-loss flags cleanly cancelled!
        int count = 0;
        for (int s = 0; s < nslots; ++s) {
            for (const LocalReq& req : per_slot_[s]) {
                if (count >= max_batch) {
                    cancel_pending(slots_[s], req);
                    continue;
                }
                std::memcpy(out_obs + size_t(count) * OBS_SIZE, req.obs,
                            size_t(OBS_SIZE) * sizeof(float));
                std::memcpy(out_mask + size_t(count) * NUM_ACTIONS, req.mask, NUM_ACTIONS);
                out_net_ids[count] = req.net_id;
                PendingLeaf pl;
                pl.slot = s;
                pl.leaf_idx = req.leaf_idx;
                pl.path_len = req.path_len;
                std::memcpy(pl.path, req.path, size_t(req.path_len) * sizeof(uint32_t));
                pl.pos = req.pos;
                pending_.push_back(pl);
                ++count;
            }
        }
        total_evals_ += count;
        return count;
    }

    // Apply GPU neural network outputs to the leaves queued by `collect_evals`,
    // expand them, back up values, and advance any games whose search finished.
    void apply_evals(const float* in_policy_probs, const float* in_wdl_probs,
                     int batch_size) {
        const int n = std::min(batch_size, int(pending_.size()));
        for (int i = 0; i < n; ++i) {
            const PendingLeaf& pl = pending_[i];
            GameSlot& slot = slots_[pl.slot];
            const float* pol = in_policy_probs + size_t(i) * NUM_ACTIONS;
            const float* wdl = in_wdl_probs + size_t(i) * 3;
            expand_and_backup(slot, pl, pol, wdl);
        }
        pending_.clear();

        // Advance any slot that reached its simulation target in parallel
        // (especially important in mode 2 where handcrafted AB runs per slot).
        const int nslots = int(slots_.size());
        pool_.parallel_for(nslots, [&](int s) {
            if (!slots_[s].done && slots_[s].sims_done >= slots_[s].target_sims) {
                finish_move_and_advance(slots_[s]);
            }
        });
    }

    int pop_samples(TeacherSample* out, int max_samples) {
        std::lock_guard<std::mutex> lk(sample_mu_);
        const int take = std::min(max_samples, int(finished_samples_.size()));
        if (take > 0) {
            std::memcpy(out, finished_samples_.data(), size_t(take) * sizeof(TeacherSample));
            finished_samples_.erase(finished_samples_.begin(),
                                    finished_samples_.begin() + take);
        }
        return take;
    }

    TeacherStats get_stats() const {
        TeacherStats st{};
        st.games_completed = games_completed_.load();
        st.a_wins = a_wins_.load();
        st.b_wins = b_wins_.load();
        st.draws = draws_.load();
        st.end_den = end_den_.load();
        st.end_no_moves = end_no_moves_.load();
        st.end_repetition = end_repetition_.load();
        st.end_length = end_length_.load();
        st.end_resign = end_resign_.load();
        st.false_resign_games = false_resign_games_.load();
        st.resign_checked_games = resign_checked_games_.load();
        st.total_plies = total_plies_.load();
        st.total_evals = total_evals_.load();
        {
            std::lock_guard<std::mutex> lk(sample_mu_);
            st.samples_available = int32_t(finished_samples_.size());
        }
        return st;
    }

    bool all_done() const {
        for (const auto& s : slots_)
            if (!s.done) return false;
        return true;
    }

private:
    struct Node {
        uint32_t parent       = UINT32_MAX;
        uint32_t first_child  = UINT32_MAX;
        uint16_t num_children = 0;
        uint16_t from         = 0xFFFF;
        uint16_t to           = 0xFFFF;
        uint16_t action       = 0;
        uint8_t  captured     = 0;
        int8_t   terminal     = 0;   // 0=ongoing, +1=stm wins, -1=stm loses, 2=draw
        uint8_t  expanded     = 0;
        uint8_t  pending_eval = 0;
        uint16_t in_flight    = 0;
        uint64_t key          = 0;
        float    prior        = 0.0f;
        uint32_t visits       = 0;
        float    value_sum    = 0.0f;
        float    win_sum      = 0.0f;
        float    draw_sum     = 0.0f;
    };

    struct LocalReq {
        uint32_t leaf_idx = 0;
        uint32_t path[MAX_TREE_DEPTH];
        int      path_len = 0;
        int32_t  net_id   = 0;
        Position pos;
        float    obs[OBS_SIZE];
        uint8_t  mask[NUM_ACTIONS];
    };

    struct PendingLeaf {
        int      slot     = 0;
        uint32_t leaf_idx = 0;
        uint32_t path[MAX_TREE_DEPTH];
        int      path_len = 0;
        Position pos;
    };

    struct GameSlot {
        int slot_id = 0;
        int game_id = -1;
        bool done = false;
        bool a_is_red = true;
        bool resign_disabled = false;
        int  consec_resign[2] = {0, 0};
        float min_q_seen[2] = {1.0f, 1.0f};

        Position pos;
        std::vector<uint64_t> history;
        std::vector<Node> nodes;
        std::vector<TeacherSample> game_samples;

        int target_sims = 0;
        int sims_done = 0;
        bool is_full_search = true;
        int root_net_id = 0;

        std::mt19937_64 rng;
        std::unique_ptr<Searcher> ab_searcher;
    };

    int count_history_reps(const GameSlot& slot, uint64_t key) const {
        int c = 0;
        for (uint64_t k : slot.history)
            if (k == key) ++c;
        return c;
    }

    // Count occurrences of `key` in game_history PLUS strict tree ancestors
    // between root (exclusive, since root is already history.back()) and
    // `parent_idx` (inclusive).
    int count_total_reps(const GameSlot& slot, uint32_t parent_idx, uint64_t key) const {
        int c = count_history_reps(slot, key);
        uint32_t cur = parent_idx;
        while (cur != UINT32_MAX && cur != 0) {
            if (slot.nodes[cur].key == key) ++c;
            cur = slot.nodes[cur].parent;
        }
        return c;
    }

    int net_id_for_stm(const GameSlot& slot, int stm) const {
        if (cfg_.mode == 0) return 0;
        if (cfg_.mode == 1) {
            if (stm == RED) return slot.a_is_red ? 0 : 1;
            return slot.a_is_red ? 1 : 0;
        }
        // mode 2: Net 0 vs Handcrafted AB
        return 0;
    }

    bool is_handcrafted_turn(const GameSlot& slot) const {
        if (cfg_.mode != 2) return false;
        const bool red_is_net = slot.a_is_red;
        return (slot.pos.stm == RED) ? !red_is_net : red_is_net;
    }

    void begin_move_search(GameSlot& slot) {
        slot.nodes.clear();
        slot.nodes.reserve(size_t(cfg_.full_sims) * 16 + 256);

        Node root;
        root.parent = UINT32_MAX;
        root.key = slot.pos.key;
        slot.nodes.push_back(root);

        slot.sims_done = 0;
        slot.root_net_id = net_id_for_stm(slot, slot.pos.stm);

        if (cfg_.mode == 0 && cfg_.full_search_prob < 1.0f) {
            std::uniform_real_distribution<float> u(0.0f, 1.0f);
            slot.is_full_search = (u(slot.rng) < cfg_.full_search_prob);
            slot.target_sims = slot.is_full_search ? cfg_.full_sims : cfg_.fast_sims;
        } else {
            slot.is_full_search = true;
            slot.target_sims = cfg_.full_sims;
        }
        if (slot.target_sims < 1) slot.target_sims = 1;
    }

    void start_next_game(GameSlot& slot) {
        while (true) {
            const int gid = next_game_id_.fetch_add(1);
            if (gid >= cfg_.total_games) {
                slot.done = true;
                return;
            }
            slot.game_id = gid;
            slot.done = false;
            slot.a_is_red = ((gid & 1) == 0);
            slot.game_samples.clear();
            slot.consec_resign[0] = slot.consec_resign[1] = 0;
            slot.min_q_seen[0] = slot.min_q_seen[1] = 1.0f;
            if (slot.ab_searcher) slot.ab_searcher->clear();

            std::uniform_real_distribution<float> u(0.0f, 1.0f);
            slot.resign_disabled =
                (!cfg_.resign_enabled) || (u(slot.rng) < cfg_.resign_check_frac);

            const int open_plies = (cfg_.mode == 0) ? 0 : cfg_.random_plies;
            slot.pos = make_paired_opening(cfg_.seed, gid / 2, open_plies, slot.history);

            // In selfplay mode 0, if random_plies > 0 we let the game start from
            // a random opening too (for Student distillation data diversity).
            if (cfg_.mode == 0 && cfg_.random_plies > 0) {
                slot.pos = make_paired_opening(cfg_.seed, gid, cfg_.random_plies, slot.history);
            }

            // Ensure starting position is non-terminal.
            Move buf[128];
            if (generate_moves(slot.pos, buf) == 0) continue;

            // If mode 2 and Handcrafted moves first, advance immediately.
            if (advance_handcrafted_turns(slot)) continue;

            begin_move_search(slot);
            return;
        }
    }

    // Plays handcrafted moves whenever it is AB's turn (mode 2).
    // Returns true if the game ended.
    bool advance_handcrafted_turns(GameSlot& slot) {
        while (!slot.done && is_handcrafted_turn(slot)) {
            SearchLimits lim;
            lim.time_limit = cfg_.ab_time_limit;
            lim.node_limit = cfg_.ab_node_limit;
            lim.max_depth = 64;
            SearchResult sr = slot.ab_searcher->search(slot.pos, lim, slot.history);
            if (sr.move.from == 0xFFFF) {
                const int red_res = (slot.pos.stm == RED) ? -1 : +1;
                conclude_game(slot, red_res, 1);
                return true;
            }
            const bool den =
                (terrain().den_owner[sr.move.to] == opposite_color(slot.pos.stm));
            const int mover = slot.pos.stm;
            make_move(slot.pos, sr.move);
            slot.history.push_back(slot.pos.key);

            if (den) {
                conclude_game(slot, mover == RED ? +1 : -1, 0);
                return true;
            }
            if (count_history_reps(slot, slot.pos.key) >= 3) {
                conclude_game(slot, 0, 2);
                return true;
            }
            if (int(slot.pos.ply) >= cfg_.max_ply) {
                conclude_game(slot, 0, 3);
                return true;
            }
            Move buf[128];
            if (generate_moves(slot.pos, buf) == 0) {
                conclude_game(slot, slot.pos.stm == RED ? -1 : +1, 1);
                return true;
            }
        }
        return false;
    }

    void conclude_game(GameSlot& slot, int red_result, uint8_t cause) {
        ++games_completed_;
        total_plies_ += int(slot.pos.ply);

        if (cfg_.mode == 0) {
            if (red_result > 0) ++a_wins_;
            else if (red_result < 0) ++b_wins_;
            else ++draws_;
        } else {
            if (red_result == 0) ++draws_;
            else {
                const bool a_won = (red_result > 0) == slot.a_is_red;
                if (a_won) ++a_wins_;
                else ++b_wins_;
            }
        }

        switch (cause) {
            case 0: ++end_den_; break;
            case 1: ++end_no_moves_; break;
            case 2: ++end_repetition_; break;
            case 3: ++end_length_; break;
            default: ++end_resign_; break;
        }

        if (cfg_.resign_enabled && slot.resign_disabled && red_result != 0) {
            ++resign_checked_games_;
            const int winner = (red_result > 0) ? RED : BLACK;
            if (slot.min_q_seen[winner] < cfg_.resign_threshold) {
                ++false_resign_games_;
            }
        }

        // Retroactively fill game outcome and KataGo-style final score margin
        // from each sample's stm view (mode 0).
        if (cfg_.mode == 0 && !slot.game_samples.empty()) {
            // Compute final material balance from Red's view.
            int mat_red = 0;
            for (int s = 0; s < NUM_SQ; ++s) {
                const int p = slot.pos.board[s];
                if (!p) continue;
                const int v = VALUE[piece_type(p)];
                mat_red += (piece_color(p) == RED) ? v : -v;
            }
            const float mat_norm = std::max(-0.8f, std::min(0.8f, float(mat_red) / 4200.0f));
            float final_margin_red = mat_norm;
            if (red_result > 0)      final_margin_red = std::max(0.5f, std::min(1.0f, 0.6f + 0.4f * mat_norm));
            else if (red_result < 0) final_margin_red = std::min(-0.5f, std::max(-1.0f, -0.6f + 0.4f * mat_norm));

            for (TeacherSample& smp : slot.game_samples) {
                const int r = (smp.stm == RED) ? red_result : -red_result;
                smp.game_result = int8_t(r);
                smp.end_cause = cause;
                smp.aux_material = (smp.stm == RED) ? final_margin_red : -final_margin_red;
            }
            std::lock_guard<std::mutex> lk(sample_mu_);
            finished_samples_.insert(finished_samples_.end(),
                                     slot.game_samples.begin(),
                                     slot.game_samples.end());
        }
        slot.game_samples.clear();
    }

    void apply_root_dirichlet(GameSlot& slot) {
        Node& root = slot.nodes[0];
        if (root.num_children <= 1 || cfg_.dirichlet_eps <= 0.0f) return;
        if (!slot.is_full_search) return;

        std::gamma_distribution<double> gamma(double(cfg_.dirichlet_alpha), 1.0);
        double noise[128];
        double sum = 0.0;
        for (uint16_t i = 0; i < root.num_children; ++i) {
            noise[i] = std::max(1e-12, gamma(slot.rng));
            sum += noise[i];
        }
        const float eps = cfg_.dirichlet_eps;
        for (uint16_t i = 0; i < root.num_children; ++i) {
            Node& c = slot.nodes[root.first_child + i];
            c.prior = (1.0f - eps) * c.prior + eps * float(noise[i] / sum);
        }
    }

    void backup_path(GameSlot& slot, const uint32_t* path, int path_len,
                     float leaf_win, float leaf_draw, float leaf_loss,
                     bool undo_virtual_loss) {
        float w = leaf_win;
        float d = leaf_draw;
        float l = leaf_loss;
        for (int i = path_len - 1; i >= 0; --i) {
            Node& n = slot.nodes[path[i]];
            if (undo_virtual_loss && n.in_flight > 0) --n.in_flight;
            ++n.visits;
            n.win_sum += w;
            n.draw_sum += d;
            n.value_sum += (w - l);
            std::swap(w, l);
        }
        ++slot.sims_done;
    }

    void cancel_pending(GameSlot& slot, const LocalReq& req) {
        slot.nodes[req.leaf_idx].pending_eval = 0;
        for (int i = 0; i < req.path_len; ++i) {
            if (slot.nodes[req.path[i]].in_flight > 0)
                --slot.nodes[req.path[i]].in_flight;
        }
    }

    // Immediate expansion of a node that has one or more 1-move den-entry wins.
    void expand_tactical_win(GameSlot& slot, uint32_t leaf_idx, const Position& pos,
                             const Move* moves, int n, int n_wins) {
        const uint32_t base = uint32_t(slot.nodes.size());
        slot.nodes.resize(base + size_t(n));
        slot.nodes[leaf_idx].first_child = base;
        slot.nodes[leaf_idx].num_children = uint16_t(n);
        slot.nodes[leaf_idx].expanded = 1;

        const float win_prior = 1.0f / float(std::max(1, n_wins));
        for (int i = 0; i < n; ++i) {
            Node& c = slot.nodes[base + i];
            c.parent = leaf_idx;
            c.from = moves[i].from;
            c.to = moves[i].to;
            c.action = uint16_t(move_to_action(moves[i], pos.stm));
            c.captured = pos.board[moves[i].to];
            Position cp = pos;
            make_move(cp, moves[i]);
            c.key = cp.key;
            const bool is_win = (terrain().den_owner[moves[i].to] == opposite_color(pos.stm));
            c.prior = is_win ? win_prior : 0.0f;
            if (is_win) {
                c.terminal = -1;
            } else if (int(cp.ply) >= cfg_.max_ply ||
                       count_total_reps(slot, leaf_idx, cp.key) >= 2) {
                c.terminal = 2;
            }
        }
    }

    void expand_and_backup(GameSlot& slot, const PendingLeaf& pl,
                           const float* policy_probs, const float* wdl_probs) {
        const uint32_t leaf_idx = pl.leaf_idx;
        slot.nodes[leaf_idx].pending_eval = 0;

        if (!slot.nodes[leaf_idx].expanded && slot.nodes[leaf_idx].terminal == 0) {
            Move moves[128];
            const int n = generate_moves(pl.pos, moves);
            if (n == 0) {
                slot.nodes[leaf_idx].terminal = -1;
                backup_path(slot, pl.path, pl.path_len, 0.0f, 0.0f, 1.0f, true);
                return;
            }
            const uint32_t base = uint32_t(slot.nodes.size());
            slot.nodes.resize(base + size_t(n));
            slot.nodes[leaf_idx].first_child = base;
            slot.nodes[leaf_idx].num_children = uint16_t(n);
            slot.nodes[leaf_idx].expanded = 1;

            float psum = 0.0f;
            for (int i = 0; i < n; ++i) {
                Node& c = slot.nodes[base + i];
                c.parent = leaf_idx;
                c.from = moves[i].from;
                c.to = moves[i].to;
                c.action = uint16_t(move_to_action(moves[i], pl.pos.stm));
                c.captured = pl.pos.board[moves[i].to];
                Position cp = pl.pos;
                make_move(cp, moves[i]);
                c.key = cp.key;
                const float p = std::max(0.0f, policy_probs[c.action]);
                c.prior = p;
                psum += p;

                if (terrain().den_owner[moves[i].to] == opposite_color(pl.pos.stm)) {
                    c.terminal = -1;
                } else if (int(cp.ply) >= cfg_.max_ply ||
                           count_total_reps(slot, leaf_idx, cp.key) >= 2) {
                    c.terminal = 2;
                }
            }
            if (psum > 1e-8f) {
                const float inv = 1.0f / psum;
                for (int i = 0; i < n; ++i) slot.nodes[base + i].prior *= inv;
            } else {
                const float unif = 1.0f / float(n);
                for (int i = 0; i < n; ++i) slot.nodes[base + i].prior = unif;
            }
            if (leaf_idx == 0) apply_root_dirichlet(slot);
        }

        float w = std::max(0.0f, std::min(1.0f, wdl_probs[0]));
        float d = std::max(0.0f, std::min(1.0f, wdl_probs[1]));
        float l = std::max(0.0f, std::min(1.0f, wdl_probs[2]));
        const float s = w + d + l;
        if (s > 1e-6f) { w /= s; d /= s; l /= s; }
        else { w = 0.0f; d = 1.0f; l = 0.0f; }

        backup_path(slot, pl.path, pl.path_len, w, d, l, true);
    }

    // Descend one leaf in `slot`.  Returns:
    //   1 = queued a GPU request in `out_req`
    //   0 = resolved locally (terminal or 1-move den win) and backed up
    //  -1 = collided with an already pending leaf (stop selecting more this batch)
    int descend_one(GameSlot& slot, LocalReq& out_req) {
        Position pos = slot.pos;
        uint32_t cur = 0;
        int depth = 0;
        out_req.path[depth++] = 0;
        ++slot.nodes[0].in_flight;

        while (true) {
            Node& n = slot.nodes[cur];

            // Terminal node?
            if (n.terminal != 0) {
                float w = (n.terminal == 1) ? 1.0f : 0.0f;
                float d = (n.terminal == 2) ? 1.0f : 0.0f;
                float l = (n.terminal == -1) ? 1.0f : 0.0f;
                backup_path(slot, out_req.path, depth, w, d, l, true);
                return 0;
            }

            // Unexpanded leaf?
            if (!n.expanded) {
                if (n.pending_eval) {
                    // Already waiting for GPU eval in this batch: undo in_flight.
                    for (int i = 0; i < depth; ++i) --slot.nodes[out_req.path[i]].in_flight;
                    return -1;
                }

                Move moves[128];
                const int nm = generate_moves(pos, moves);
                if (nm == 0) {
                    n.terminal = -1;
                    backup_path(slot, out_req.path, depth, 0.0f, 0.0f, 1.0f, true);
                    return 0;
                }

                // Exact 1-move den-entry win solver!
                int n_wins = 0;
                for (int i = 0; i < nm; ++i) {
                    if (terrain().den_owner[moves[i].to] == opposite_color(pos.stm)) {
                        ++n_wins;
                    }
                }
                if (n_wins > 0) {
                    expand_tactical_win(slot, cur, pos, moves, nm, n_wins);
                    backup_path(slot, out_req.path, depth, 1.0f, 0.0f, 0.0f, true);
                    return 0;
                }

                // Queue for batched GPU neural network evaluation.
                n.pending_eval = 1;
                out_req.leaf_idx = cur;
                out_req.path_len = depth;
                out_req.net_id = slot.root_net_id;
                out_req.pos = pos;
                const int rep_cnt = (cur == 0)
                    ? std::max(0, count_history_reps(slot, pos.key) - 1)
                    : count_total_reps(slot, n.parent, pos.key);
                encode_observation(pos, rep_cnt, cfg_.max_ply, out_req.obs);
                fill_legal_mask(pos, out_req.mask);
                return 1;
            }

            if (n.num_children == 0 || depth >= MAX_TREE_DEPTH - 1) {
                backup_path(slot, out_req.path, depth, 0.0f, 1.0f, 0.0f, true);
                return 0;
            }

            // PUCT selection with FPU reduction & virtual loss.
            const uint32_t parent_n = n.visits + n.in_flight;
            const float sqrt_n = std::sqrt(float(std::max<uint32_t>(1, parent_n)));
            const float c_eff = cfg_.c_puct +
                std::log((1.0f + float(parent_n) + 19652.0f) / 19652.0f);
            const float parent_q = (n.visits > 0) ? (n.value_sum / float(n.visits)) : 0.0f;
            const float fpu_q = (cur == 0)
                ? parent_q
                : std::max(-1.0f, parent_q - cfg_.fpu_reduction);

            uint32_t best_c = n.first_child;
            float best_score = -1e30f;
            const uint32_t base = n.first_child;
            for (uint16_t i = 0; i < n.num_children; ++i) {
                const uint32_t cid = base + i;
                const Node& c = slot.nodes[cid];
                const uint32_t cn = c.visits + c.in_flight;
                float q;
                if (cn == 0) {
                    q = fpu_q;
                } else {
                    q = (-c.value_sum - cfg_.virtual_loss * float(c.in_flight)) / float(cn);
                }
                const float u = c_eff * c.prior * sqrt_n / (1.0f + float(cn));
                const float s = q + u;
                if (s > best_score) {
                    best_score = s;
                    best_c = cid;
                }
            }

            const Node& chosen = slot.nodes[best_c];
            make_move(pos, Move{chosen.from, chosen.to});
            cur = best_c;
            out_req.path[depth++] = cur;
            ++slot.nodes[cur].in_flight;
        }
    }

    void step_slot_collect(GameSlot& slot, std::vector<LocalReq>& out) {
        const int want_leaves = std::max(1, cfg_.leaves_per_game);
        int safety = 0;
        while (!slot.done && int(out.size()) < want_leaves && ++safety < 65536) {
            if (slot.sims_done >= slot.target_sims) {
                finish_move_and_advance(slot);
                continue;
            }
            const int remaining = slot.target_sims - slot.sims_done;
            if (int(out.size()) >= remaining) break;

            LocalReq req;
            const int r = descend_one(slot, req);
            if (r == 1) {
                out.push_back(req);
            } else if (r == -1) {
                break;  // wait for the already-pending leaf eval
            }
            // r == 0: resolved locally, keep looping
        }
    }

    void finish_move_and_advance(GameSlot& slot) {
        const Node& root = slot.nodes[0];
        if (root.num_children == 0) {
            conclude_game(slot, slot.pos.stm == RED ? -1 : +1, 1);
            start_next_game(slot);
            return;
        }

        // Compute visit distribution & root value.
        uint32_t total_visits = 0;
        uint32_t best_visits = 0;
        uint32_t best_child = root.first_child;
        float best_prior = -1.0f;
        float total_prior = 0.0f;
        for (uint16_t i = 0; i < root.num_children; ++i) {
            const Node& c = slot.nodes[root.first_child + i];
            total_visits += c.visits;
            total_prior += std::max(0.0f, c.prior);
            if (c.visits > best_visits) {
                best_visits = c.visits;
                best_child = root.first_child + i;
            }
            if (c.prior > best_prior) {
                best_prior = c.prior;
            }
        }
        if (total_visits == 0) {
            // Only root was expanded (e.g., target_sims == 1): fall back to
            // child priors (which puts 1.0 on any 1-move den win) instead of
            // picking a random legal move.
            uint32_t tied[128];
            int nt = 0;
            for (uint16_t i = 0; i < root.num_children; ++i) {
                const uint32_t cid = root.first_child + i;
                if (slot.nodes[cid].prior >= best_prior - 1e-6f) tied[nt++] = cid;
            }
            best_child = (nt > 1) ? tied[slot.rng() % nt]
                                  : (nt == 1 ? tied[0] : root.first_child);
        }

        const float root_q = root.visits ? (root.value_sum / float(root.visits)) : 0.0f;
        const float root_w = root.visits ? (root.win_sum / float(root.visits)) : 0.0f;
        const float root_d = root.visits ? (root.draw_sum / float(root.visits)) : 1.0f;
        const float root_l = std::max(0.0f, 1.0f - root_w - root_d);

        // Track minimum Q seen per side for false-resignation check.
        if (root_q < slot.min_q_seen[slot.pos.stm])
            slot.min_q_seen[slot.pos.stm] = root_q;

        // Resignation check (only when enabled and not a check-game).
        if (!slot.resign_disabled && slot.pos.ply >= 10) {
            if (root_q < cfg_.resign_threshold) {
                ++slot.consec_resign[slot.pos.stm];
                if (slot.consec_resign[slot.pos.stm] >= 4) {
                    const int red_res = (slot.pos.stm == RED) ? -1 : +1;
                    conclude_game(slot, red_res, 4);
                    start_next_game(slot);
                    return;
                }
            } else {
                slot.consec_resign[slot.pos.stm] = 0;
            }
        }

        // Choose move (optional random exploration move, temperature sampling, or greedy).
        uint32_t chosen_idx = best_child;
        bool is_random_move = false;
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        if (cfg_.mode == 0 && cfg_.random_move_prob > 0.0f &&
            u01(slot.rng) < cfg_.random_move_prob) {
            // Avoid accidentally skipping a 1-move den win on a random move.
            bool has_den_win = false;
            for (uint16_t i = 0; i < root.num_children; ++i) {
                const Node& c = slot.nodes[root.first_child + i];
                if (terrain().den_owner[c.to] == opposite_color(slot.pos.stm)) {
                    chosen_idx = root.first_child + i;
                    has_den_win = true;
                    break;
                }
            }
            if (!has_den_win) {
                chosen_idx = root.first_child + (slot.rng() % root.num_children);
                is_random_move = true;
            }
        } else {
            const float temp = (int(slot.pos.ply) < cfg_.temp_moves)
                                   ? cfg_.temp_init
                                   : cfg_.temp_final;
            if (temp > 0.05f && total_visits > 0) {
                double weights[128];
                double wsum = 0.0;
                const double inv_t = 1.0 / double(temp);
                const double inv_best = 1.0 / double(std::max<uint32_t>(1, best_visits));
                for (uint16_t i = 0; i < root.num_children; ++i) {
                    const uint32_t v = slot.nodes[root.first_child + i].visits;
                    weights[i] = (v > 0) ? std::pow(double(v) * inv_best, inv_t) : 0.0;
                    wsum += weights[i];
                }
                if (wsum > 0.0) {
                    double r = std::uniform_real_distribution<double>(0.0, wsum)(slot.rng);
                    chosen_idx = root.first_child + root.num_children - 1;
                    for (uint16_t i = 0; i < root.num_children; ++i) {
                        r -= weights[i];
                        if (r <= 0.0) { chosen_idx = root.first_child + i; break; }
                    }
                }
            } else if (total_visits > 0) {
                // Random tie-break among moves tied for best_visits.
                uint32_t tied[128];
                int nt = 0;
                for (uint16_t i = 0; i < root.num_children; ++i) {
                    const uint32_t cid = root.first_child + i;
                    if (slot.nodes[cid].visits == best_visits) tied[nt++] = cid;
                }
                if (nt > 1) chosen_idx = tied[slot.rng() % nt];
            } else {
                // total_visits == 0: best_child was already selected by highest prior.
                chosen_idx = best_child;
            }
        }

        const Node& chosen = slot.nodes[chosen_idx];
        const Move m{chosen.from, chosen.to};
        const Move best_m{slot.nodes[best_child].from, slot.nodes[best_child].to};
        const bool best_is_tactical =
            (slot.pos.board[best_m.to] != 0) ||
            (terrain().den_owner[best_m.to] == opposite_color(slot.pos.stm));

        // Record training sample in self-play mode (mode 0).
        if (cfg_.mode == 0) {
            TeacherSample smp{};
            std::memcpy(smp.board, slot.pos.board, NUM_SQ);
            smp.stm = slot.pos.stm;
            smp.ply = slot.pos.ply;
            smp.rep_count = uint8_t(std::min(2, std::max(0, count_history_reps(slot, slot.pos.key) - 1)));
            smp.flags = uint8_t((slot.is_full_search ? 1 : 0) |
                                (best_is_tactical ? 2 : 0) |
                                (is_random_move ? 4 : 0));
            smp.root_q = root_q;
            smp.root_wdl[0] = root_w;
            smp.root_wdl[1] = root_d;
            smp.root_wdl[2] = root_l;
            smp.aux_material = compute_aux_material(slot.pos);
            std::memset(smp.policy, 0, sizeof(smp.policy));
            if (total_visits > 0) {
                const float inv = 1.0f / float(total_visits);
                for (uint16_t i = 0; i < root.num_children; ++i) {
                    const Node& c = slot.nodes[root.first_child + i];
                    smp.policy[c.action] = float(c.visits) * inv;
                }
            } else if (total_prior > 1e-8f) {
                const float inv = 1.0f / total_prior;
                for (uint16_t i = 0; i < root.num_children; ++i) {
                    const Node& c = slot.nodes[root.first_child + i];
                    smp.policy[c.action] = std::max(0.0f, c.prior) * inv;
                }
            } else {
                const float unif = 1.0f / float(root.num_children);
                for (uint16_t i = 0; i < root.num_children; ++i) {
                    const Node& c = slot.nodes[root.first_child + i];
                    smp.policy[c.action] = unif;
                }
            }
            slot.game_samples.push_back(smp);
        }

        // Apply move to game state.
        const int mover = slot.pos.stm;
        const bool den_entry = (terrain().den_owner[m.to] == opposite_color(mover));
        make_move(slot.pos, m);
        slot.history.push_back(slot.pos.key);

        if (den_entry) {
            conclude_game(slot, mover == RED ? +1 : -1, 0);
            start_next_game(slot);
            return;
        }
        if (count_history_reps(slot, slot.pos.key) >= 3) {
            conclude_game(slot, 0, 2);
            start_next_game(slot);
            return;
        }
        if (int(slot.pos.ply) >= cfg_.max_ply) {
            conclude_game(slot, 0, 3);
            start_next_game(slot);
            return;
        }
        Move buf[128];
        if (generate_moves(slot.pos, buf) == 0) {
            conclude_game(slot, slot.pos.stm == RED ? -1 : +1, 1);
            start_next_game(slot);
            return;
        }

        // In mode 2, let Handcrafted AB play its reply right away.
        if (advance_handcrafted_turns(slot)) {
            start_next_game(slot);
            return;
        }

        begin_move_search(slot);
    }

    TeacherConfig cfg_;
    std::vector<GameSlot> slots_;
    std::vector<std::vector<LocalReq>> per_slot_;
    std::vector<PendingLeaf> pending_;

    std::atomic<int> next_game_id_{0};
    std::atomic<int> games_completed_{0};
    std::atomic<int> a_wins_{0};
    std::atomic<int> b_wins_{0};
    std::atomic<int> draws_{0};
    std::atomic<int> end_den_{0};
    std::atomic<int> end_no_moves_{0};
    std::atomic<int> end_repetition_{0};
    std::atomic<int> end_length_{0};
    std::atomic<int> end_resign_{0};
    std::atomic<int> false_resign_games_{0};
    std::atomic<int> resign_checked_games_{0};
    std::atomic<int> total_plies_{0};
    std::atomic<int64_t> total_evals_{0};

    mutable std::mutex sample_mu_;
    std::vector<TeacherSample> finished_samples_;

    // Declared last so worker threads are joined FIRST on destruction.
    SlotThreadPool pool_;
};

}  // namespace jungle
