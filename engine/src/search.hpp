// search.hpp -- Iterative-deepening alpha-beta search with a transposition
// table, move ordering and repetition detection.
//
// The search is evaluation-agnostic: it can be driven either by the
// handcrafted evaluation or by the NNUE network, which lets us run a
// controlled "same search, different evaluation" ablation.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "eval.hpp"
#include "jungle.hpp"
#include "nnue.hpp"

namespace jungle {

constexpr int MAX_PLY = 96;

enum Bound : uint8_t { BOUND_EXACT = 0, BOUND_LOWER = 1, BOUND_UPPER = 2 };

struct TTEntry {
    uint64_t key    = 0;
    int32_t  score  = 0;
    int16_t  depth  = -1;
    uint8_t  bound  = BOUND_EXACT;
    uint16_t move   = 0xFFFF;
    uint8_t  valid  = 0;
};

struct SearchLimits {
    int      max_depth = 64;
    double   time_limit = 0.0;    // seconds; 0 => unlimited
    uint64_t node_limit = 0;      // 0 => unlimited

    // Moves the search must not play.  The web front end needs this: it
    // knows the history of the game and can rule out a move that would
    // repeat a position, and the engine has no way of knowing that on its
    // own.
    const std::vector<Move>* banned = nullptr;
};

struct SearchResult {
    Move   move;
    int    score = 0;
    int    depth = 0;
    uint64_t nodes = 0;
    double time = 0.0;

    // Diagnostics: how many nodes the last completed iteration cost, and how
    // many the aborted one burned.  When the aborted iteration costs more
    // than the completed one, the search is spending its budget on a depth
    // it never finishes.
    uint64_t nodes_last_iteration = 0;
    uint64_t nodes_aborted = 0;
};

class Searcher {
public:
    explicit Searcher(const Evaluator& ev, size_t tt_mb = 64) : ev_(ev) {
        const size_t raw_entries = std::max<size_t>(
            1024, (tt_mb * 1024 * 1024) / sizeof(TTEntry));
        size_t entries = 1;
        while ((entries << 1) <= raw_entries) entries <<= 1;
        tt_.resize(entries);
        tt_mask_ = entries - 1;
        clear();
    }

    void clear() {
        std::fill(tt_.begin(), tt_.end(), TTEntry{});
        std::memset(killers_, 0xFF, sizeof(killers_));
        std::memset(history_heur_, 0, sizeof(history_heur_));
    }

    // `history` holds the keys of all positions played so far in the game so
    // that repetition can be detected (three-fold repetition is a draw).
    SearchResult search(Position& pos, const SearchLimits& limits,
                         std::vector<uint64_t>& history) {
        start_time_ = std::chrono::steady_clock::now();
        node_limit_ = limits.node_limit;
        time_limit_ = limits.time_limit;
        nodes_ = 0;
        aborted_ = false;
        history_ = &history;
        root_best_ = Move{0xFFFF, 0xFFFF};
        banned_ = limits.banned;

        std::memset(killers_, 0xFF, sizeof(killers_));
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < NUM_SQ; ++f)
                for (int t = 0; t < NUM_SQ; ++t)
                    history_heur_[c][f][t] >>= 1;

        // Bring the NNUE feature accumulators in line with the root
        // position; from here on they are maintained incrementally by
        // on_move() as the tree is traversed.
        ev_.refresh(pos);

        SearchResult best;
        best.move = Move{0xFFFF, 0xFFFF};

        int prev_score = 0;
        uint64_t nodes_before_iteration = 0;
        for (int depth = 1; depth <= limits.max_depth; ++depth) {
            nodes_before_iteration = nodes_;
            int alpha = -MATE_SCORE - 1;
            int beta  =  MATE_SCORE + 1;
            int delta = 120;
            if (depth >= 4 && std::abs(prev_score) < MATE_THRESHOLD - 100) {
                alpha = std::max(-MATE_SCORE - 1, prev_score - delta);
                beta  = std::min( MATE_SCORE + 1, prev_score + delta);
            }

            int score = 0;
            while (true) {
                root_best_ = Move{0xFFFF, 0xFFFF};
                score = alphabeta(pos, depth, alpha, beta, 0);
                if (aborted_) break;
                if (score <= alpha) {
                    beta = (alpha + beta) / 2;
                    alpha = std::max(-MATE_SCORE - 1, score - delta);
                    delta = (delta >= 1500) ? MATE_SCORE : delta * 2;
                } else if (score >= beta) {
                    beta = std::min(MATE_SCORE + 1, score + delta);
                    delta = (delta >= 1500) ? MATE_SCORE : delta * 2;
                } else {
                    break;
                }
                if (delta >= MATE_SCORE) {
                    alpha = -MATE_SCORE - 1;
                    beta  =  MATE_SCORE + 1;
                }
            }

            if (aborted_) {
                best.nodes_aborted = nodes_ - nodes_before_iteration;
                break;
            }
            best.nodes_last_iteration = nodes_ - nodes_before_iteration;
            prev_score = score;
            best.score = score;
            best.depth = depth;
            if (root_best_.from != 0xFFFF) best.move = root_best_;

            if (std::abs(score) >= MATE_THRESHOLD) break;   // mate found
            if (limits.time_limit > 0.0 && out_of_time()) break;
        }

        if (best.move.from == 0xFFFF) {
            Move buf[128];
            int n = generate_moves(pos, buf);
            n = filter_banned(buf, n);
            if (n > 0) best.move = buf[0];
        }
        best.nodes = nodes_;
        best.time = elapsed();
        return best;
    }

private:
    // --- TT --------------------------------------------------------------
    static int to_tt_score(int score, int ply) {
        if (score >= MATE_THRESHOLD)  return score + ply;
        if (score <= -MATE_THRESHOLD) return score - ply;
        return score;
    }
    static int from_tt_score(int score, int ply) {
        if (score >= MATE_THRESHOLD)  return score - ply;
        if (score <= -MATE_THRESHOLD) return score + ply;
        return score;
    }

    TTEntry& tt_probe(uint64_t key) {
        return tt_[key & tt_mask_];
    }

    // O(1) check whether the side to move has a piece standing on one of the
    // three squares orthogonally adjacent to the opponent's den (all three
    // are opponent traps; stepping from any of them into the empty opponent
    // den is always legal and wins immediately).
    static bool can_enter_enemy_den(const Position& pos) {
        if (pos.stm == RED) {
            // Black den at (0,3)=3; neighbours (0,2)=2, (0,4)=4, (1,3)=10
            if (pos.board[3] != 0) return false;
            const uint8_t a = pos.board[2], b = pos.board[4], c = pos.board[10];
            return (a >= 1 && a <= 8) || (b >= 1 && b <= 8) || (c >= 1 && c <= 8);
        } else {
            // Red den at (8,3)=59; neighbours (8,2)=58, (8,4)=60, (7,3)=52
            if (pos.board[59] != 0) return false;
            const uint8_t a = pos.board[58], b = pos.board[60], c = pos.board[52];
            return (a >= 9) || (b >= 9) || (c >= 9);
        }
    }

    double elapsed() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_)
            .count();
    }
    bool out_of_time() const {
        if (time_limit_ <= 0.0) return false;
        return elapsed() >= time_limit_;
    }
    bool out_of_nodes() const {
        if (node_limit_ == 0) return false;
        return nodes_ >= node_limit_;
    }

    // --- Ordering --------------------------------------------------------
    struct ScoredMove {
        Move  move;
        int   score;
    };

    int move_priority(const Position& pos, Move m, int tt_from, int tt_to, int ply) const {
        if (m.from == tt_from && m.to == tt_to) return 2'000'000;
        if (terrain().den_owner[m.to] == opposite_color(pos.stm)) return 1'900'000;
        const int captured = pos.board[m.to];
        const int mover    = pos.board[m.from];
        if (captured) {
            int victim = piece_type(captured);
            if (terrain().trap_owner[m.to] == piece_color(mover)) victim = 9;
            int attacker = piece_type(mover);
            return 1'000'000 + victim * 1000 - attacker * 10;
        }
        const uint16_t enc = uint16_t((m.from << 6) | m.to);
        if (ply < MAX_PLY) {
            if (killers_[ply][0] == enc) return 900'000;
            if (killers_[ply][1] == enc) return 850'000;
        }
        const int adv = (14 - eval_tables().dist_to_enemy[pos.stm][m.to]) * 20;
        return history_heur_[pos.stm][m.from][m.to] + adv;
    }

    void order_moves(const Position& pos, Move* moves, int n, int tt_from, int tt_to,
                     int ply, ScoredMove* out) const {
        for (int i = 0; i < n; ++i) {
            out[i].move = moves[i];
            out[i].score = move_priority(pos, moves[i], tt_from, tt_to, ply);
        }
        std::sort(out, out + n, [](const ScoredMove& a, const ScoredMove& b) {
            return a.score > b.score;
        });
    }

    // Remove the moves the caller has ruled out (root only).
    int filter_banned(Move* moves, int n) const {
        if (!banned_ || banned_->empty()) return n;
        int k = 0;
        for (int i = 0; i < n; ++i) {
            bool drop = false;
            for (const Move& b : *banned_) {
                if (b.from == moves[i].from && b.to == moves[i].to) { drop = true; break; }
            }
            if (!drop) moves[k++] = moves[i];
        }
        return k;
    }

    // --- Core ------------------------------------------------------------
    int alphabeta(Position& pos, int depth, int alpha, int beta, int ply) {
        ++nodes_;
        if ((nodes_ & 1023) == 0) {
            if (out_of_time() || out_of_nodes()) {
                aborted_ = true;
                return 0;
            }
        }
        if (aborted_) return 0;

        if (ply >= MAX_PLY - 1) return ev_.eval_cached(pos);

        const bool is_pv = (beta - alpha) > 1;
        const int alpha_orig = alpha;

        // Draw by repetition?
        if (ply > 0) {
            int repeats = 0;
            for (int i = int(history_->size()) - 1; i >= 0; --i) {
                if ((*history_)[i] == pos.key) {
                    if (++repeats >= 2) return 0;
                }
            }
        }

        TTEntry& tte = tt_probe(pos.key);
        int tt_from = 0xFFFF, tt_to = 0xFFFF;
        if (tte.valid && tte.key == pos.key) {
            tt_from = tte.move >> 6;
            tt_to = tte.move & 63;
            if (tte.depth >= depth && !is_pv && ply > 0) {
                const int tt_score = from_tt_score(tte.score, ply);
                if (tte.bound == BOUND_EXACT) return tt_score;
                if (tte.bound == BOUND_LOWER && tt_score >= beta) return tt_score;
                if (tte.bound == BOUND_UPPER && tt_score <= alpha) return tt_score;
            }
        }

        if (depth <= 0) {
            return quiesce(pos, alpha, beta, ply);
        }

        Move moves[128];
        int n = generate_moves(pos, moves);
        if (ply == 0) n = filter_banned(moves, n);
        if (n == 0) return -STUCK_SCORE + ply;  // no legal move: a big loss, not a mate

        ScoredMove ordered[128];
        order_moves(pos, moves, n, tt_from, tt_to, ply, ordered);

        int best = -MATE_SCORE - 1;
        Move best_move{0xFFFF, 0xFFFF};

        for (int i = 0; i < n; ++i) {
            const Move m = ordered[i].move;

            // Winning move straight into the opponent's den?
            if (terrain().den_owner[m.to] == opposite_color(pos.stm)) {
                best = MATE_SCORE - ply - 1;
                best_move = m;
                if (ply == 0) root_best_ = m;
                break;
            }

            const int moved    = pos.board[m.from];
            const int captured = pos.board[m.to];
            const bool is_trap_threat =
                (terrain().trap_owner[m.to] == opposite_color(pos.stm));
            const uint16_t enc = uint16_t((m.from << 6) | m.to);
            const bool is_killer = (ply < MAX_PLY) &&
                (killers_[ply][0] == enc || killers_[ply][1] == enc);

            make_move(pos, m);
            ev_.on_move(m.from, m.to, moved, captured, true);
            history_->push_back(pos.key);

            int score;
            if (i == 0) {
                score = -alphabeta(pos, depth - 1, -beta, -alpha, ply + 1);
            } else {
                // Late move reductions for quiet, non-killer, non-den-threat moves.
                int reduction = 0;
                if (depth >= 3 && !captured && !is_killer && !is_trap_threat &&
                    ply > 0 && i >= 4) {
                    reduction = (depth >= 6 && i >= 12) ? 2 : 1;
                }
                score = -alphabeta(pos, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1);
                if (!aborted_ && score > alpha && reduction > 0)
                    score = -alphabeta(pos, depth - 1, -alpha - 1, -alpha, ply + 1);
                if (!aborted_ && score > alpha && score < beta)
                    score = -alphabeta(pos, depth - 1, -beta, -alpha, ply + 1);
            }

            history_->pop_back();
            undo_move(pos, m, captured);
            ev_.on_move(m.from, m.to, moved, captured, false);

            if (aborted_) return 0;

            if (score > best) {
                best = score;
                best_move = m;
                if (ply == 0) root_best_ = m;
                if (score > alpha) alpha = score;
                if (alpha >= beta) {
                    if (!captured && ply < MAX_PLY) {
                        if (killers_[ply][0] != enc) {
                            killers_[ply][1] = killers_[ply][0];
                            killers_[ply][0] = enc;
                        }
                        int& h = history_heur_[pos.stm][m.from][m.to];
                        h += depth * depth;
                        if (h > 400'000) h = 400'000;
                    }
                    break;
                }
            }
        }

        if (!aborted_ && best_move.from != 0xFFFF) {
            tte.key   = pos.key;
            tte.valid = 1;
            tte.depth = int16_t(depth);
            tte.score = to_tt_score(best, ply);
            tte.move  = uint16_t((best_move.from << 6) | best_move.to);
            if (best <= alpha_orig) tte.bound = BOUND_UPPER;
            else if (best >= beta)  tte.bound = BOUND_LOWER;
            else                    tte.bound = BOUND_EXACT;
        }
        return best;
    }

    // Capture + immediate-den-entry quiescence search.
    int quiesce(Position& pos, int alpha, int beta, int ply) {
        ++nodes_;
        if ((nodes_ & 1023) == 0 && (out_of_time() || out_of_nodes())) {
            aborted_ = true;
            return 0;
        }
        if (aborted_) return 0;

        // Check immediate 1-move win into enemy den BEFORE skipping quiet moves:
        // enemy den is always empty, so a capture-only loop would never see it.
        if (ply > 0 && can_enter_enemy_den(pos))
            return MATE_SCORE - ply - 1;

        int stand = ev_.eval_cached(pos);
        if (ply >= MAX_PLY - 1) return stand;
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;

        Move moves[128];
        int n = generate_moves(pos, moves);
        if (ply == 0) n = filter_banned(moves, n);
        ScoredMove ordered[128];
        order_moves(pos, moves, n, 0xFFFF, 0xFFFF, ply, ordered);

        for (int i = 0; i < n; ++i) {
            const Move m = ordered[i].move;
            if (terrain().den_owner[m.to] == opposite_color(pos.stm))
                return MATE_SCORE - ply - 1;
            if (!pos.board[m.to]) continue;                 // captures only
            const int moved    = pos.board[m.from];
            const int captured = pos.board[m.to];
            make_move(pos, m);
            ev_.on_move(m.from, m.to, moved, captured, true);
            history_->push_back(pos.key);
            const int score = -quiesce(pos, -beta, -alpha, ply + 1);
            history_->pop_back();
            undo_move(pos, m, captured);
            ev_.on_move(m.from, m.to, moved, captured, false);
            if (aborted_) return 0;
            if (score >= beta) return score;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    Evaluator ev_;
    std::vector<TTEntry> tt_;
    size_t tt_mask_ = 0;
    uint16_t killers_[MAX_PLY][2];
    int history_heur_[2][NUM_SQ][NUM_SQ];
    std::chrono::steady_clock::time_point start_time_;
    uint64_t nodes_ = 0;
    uint64_t node_limit_ = 0;
    double   time_limit_ = 0.0;
    bool     aborted_ = false;
    Move     root_best_{0xFFFF, 0xFFFF};
    std::vector<uint64_t>* history_ = nullptr;
    const std::vector<Move>* banned_ = nullptr;
};

}  // namespace jungle
