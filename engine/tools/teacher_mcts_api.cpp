// teacher_mcts_api.cpp -- Flat C ABI for the C++ Batched AlphaZero/KataGo MCTS
// Teacher engine (built as build/libteacher_mcts.so / .dylib).
//
// Python/PyTorch calls this library via ctypes: C++ handles all rules, Zobrist
// hashing, 3-fold repetition, PUCT selection, Dirichlet noise, virtual loss,
// and parallel games while PyTorch runs batched BF16/TF32 GPU inference on the
// SE-ResNet Teacher model.
#include <cstdint>
#include <cstring>
#include <random>

#include "../src/teacher_mcts.hpp"

using namespace jungle;

extern "C" {

int tmcts_config_size() { return int(sizeof(TeacherConfig)); }
int tmcts_sample_size() { return int(sizeof(TeacherSample)); }
int tmcts_stats_size()  { return int(sizeof(TeacherStats)); }
int tmcts_obs_channels() { return OBS_CHANNELS; }
int tmcts_num_actions()  { return NUM_ACTIONS; }

void* tmcts_runner_create(const TeacherConfig* cfg) {
    if (!cfg) return nullptr;
    return static_cast<void*>(new TeacherBatchRunner(*cfg));
}

void tmcts_runner_destroy(void* handle) {
    delete static_cast<TeacherBatchRunner*>(handle);
}

int tmcts_runner_collect(void* handle, float* out_obs, uint8_t* out_mask,
                         int32_t* out_net_ids, int max_batch) {
    if (!handle) return 0;
    return static_cast<TeacherBatchRunner*>(handle)->collect_evals(
        out_obs, out_mask, out_net_ids, max_batch);
}

void tmcts_runner_apply(void* handle, const float* in_policy_probs,
                        const float* in_wdl_probs, int batch_size) {
    if (!handle) return;
    static_cast<TeacherBatchRunner*>(handle)->apply_evals(
        in_policy_probs, in_wdl_probs, batch_size);
}

int tmcts_runner_pop_samples(void* handle, TeacherSample* out_samples,
                             int max_samples) {
    if (!handle) return 0;
    return static_cast<TeacherBatchRunner*>(handle)->pop_samples(
        out_samples, max_samples);
}

void tmcts_runner_stats(void* handle, TeacherStats* out_stats) {
    if (!handle || !out_stats) return;
    *out_stats = static_cast<TeacherBatchRunner*>(handle)->get_stats();
}

int tmcts_runner_all_done(void* handle) {
    if (!handle) return 1;
    return static_cast<TeacherBatchRunner*>(handle)->all_done() ? 1 : 0;
}

// Fast C++ batch encoder so training & inference use the exact same 26-channel
// observation layout with zero drift.
void tmcts_encode_boards(const uint8_t* boards, const uint8_t* stms,
                         const uint16_t* plies, const uint8_t* reps,
                         int count, int max_ply, float* out_obs) {
    for (int i = 0; i < count; ++i) {
        Position pos;
        std::memcpy(pos.board, boards + size_t(i) * NUM_SQ, NUM_SQ);
        pos.stm = stms[i];
        pos.ply = plies ? plies[i] : 0;
        const int rep = reps ? int(reps[i]) : 0;
        encode_observation(pos, rep, max_ply, out_obs + size_t(i) * OBS_SIZE);
    }
}

void tmcts_legal_masks(const uint8_t* boards, const uint8_t* stms,
                       int count, uint8_t* out_masks) {
    for (int i = 0; i < count; ++i) {
        Position pos;
        std::memcpy(pos.board, boards + size_t(i) * NUM_SQ, NUM_SQ);
        pos.stm = stms[i];
        fill_legal_mask(pos, out_masks + size_t(i) * NUM_ACTIONS);
    }
}

// Self-test: prove 1-to-1 bijection between generate_moves(), move_to_action(),
// action_to_move(), and move_is_legal() across random legal games.
// Returns 0 on PASS, positive error count on FAIL.
int tmcts_verify_action_bijection(int num_games, int max_plies, uint64_t seed) {
    std::mt19937_64 rng(seed);
    int errors = 0;
    for (int g = 0; g < num_games; ++g) {
        Position pos;
        for (int p = 0; p < max_plies; ++p) {
            Move moves[128];
            const int n = generate_moves(pos, moves);
            if (n == 0) break;

            uint8_t seen[NUM_ACTIONS];
            std::memset(seen, 0, sizeof(seen));
            for (int i = 0; i < n; ++i) {
                if (!move_is_legal(pos, moves[i], pos.stm)) ++errors;
                const int act = move_to_action(moves[i], pos.stm);
                if (act < 0 || act >= NUM_ACTIONS) { ++errors; continue; }
                if (seen[act]) ++errors;  // collision!
                seen[act] = 1;
                const Move back = action_to_move(pos, act);
                if (back != moves[i]) ++errors;
            }
            for (int a = 0; a < NUM_ACTIONS; ++a) {
                if (!seen[a]) {
                    const Move m = action_to_move(pos, a);
                    if (m.from != 0xFFFF) ++errors;  // illegal action decoded as legal!
                }
            }
            const Move pick = moves[rng() % n];
            if (terrain().den_owner[pick.to] == opposite_color(pos.stm)) break;
            make_move(pos, pick);
        }
    }
    return errors;
}

}  // extern "C"
