// nnue.hpp -- Int8 NNUE network: binary format, loading and inference.
//
// The architecture follows Stockfish's "perspective" network:
//
//     features (2 perspectives) -> FT(1008 -> 512) -> H1(512 -> 512)
//                                        -> H2(512 -> 512)
//                                        -> OUT(concat -> 1)
//
// Two perspectives are used:
//   * RED   -- Red is "own", board as-is.
//   * BLACK -- Black is "own", board flipped vertically so that each side's
//               own den always sits at (8,3).
//
// Because the board is vertically symmetric (dens mirror, traps mirror, the
// river mirrors) this flip is a legal relabelling of the position and makes
// the network's job much easier.
//
// Quantisation (per output row, exactly reproduced by train/model.py):
//   M[o]   = max_i |W[o][i]|
//   Wq[o]  = round(W[o] / M[o] * 127)                (int8)
//   scale[o] = M[o] / 127
//   forward: acc[o] = sum_i Wq[o][i] * x[i]           (int32)
//             y[o]   = clamp(round(acc[o] * scale[o]), 0, 127)
// The input of every layer after the FT is therefore an int8 in [0,127].
#pragma once

#include <cmath>
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE4_1__)
#include <smmintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "eval.hpp"
#include "jungle.hpp"

namespace jungle {

constexpr int NUM_BUCKETS = 16;  // 8 own piece types + 8 their piece types
constexpr int FT_INPUT    = NUM_SQ * NUM_BUCKETS;  // 1008

// square s (as seen from Black's perspective) -> flipped square
inline int flip_square(int s) {
    const int r = s / WIDTH, c = s % WIDTH;
    return (HEIGHT - 1 - r) * WIDTH + c;
}

// Feature index for a piece standing on `sq` (board coordinates) seen from
// `own_color`'s perspective.
inline int feature_index(int sq, int piece, int own_color) {
    const int t = piece_type(piece) - 1;  // 0..7
    const bool own = (piece_color(piece) == own_color);
    const int s = (own_color == RED) ? sq : flip_square(sq);
    const int bucket = own ? t : (NUM_BUCKETS / 2 + t);
    return s * NUM_BUCKETS + bucket;
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------

struct NnueNetwork {
    uint32_t version    = 0;   // 3 = legacy per-perspective CReLU, 4 = Stockfish SCReLU + PSQT
    uint32_t ft_hidden  = 0;
    uint32_t hidden     = 0;   // v3: h1==h2==hidden; v4: h1_hidden
    uint32_t h2_hidden  = 0;   // v4: second hidden layer width
    uint32_t num_layers = 2;

    // --- Version 3 weights (legacy) ---
    std::vector<int8_t>  ft_w;    // [FT_INPUT][ft_hidden]  (transposed)
    std::vector<float>   ft_scale;// [ft_hidden]
    std::vector<float>   ft_bias; // [ft_hidden]
    std::vector<int8_t>  h_w[2];  // [hidden][in]
    std::vector<float>   h_scale[2];
    std::vector<float>   h_bias[2];
    std::vector<int8_t>  out_w;   // [2*hidden]
    float                out_scale = 0.f;
    float                out_bias = 0.f;

    // --- Version 4 weights (Stockfish-style SCReLU + PSQT) ---
    uint32_t             qa = 128;
    uint32_t             qb = 64;
    float                eval_scale = 400.0f;
    std::vector<int16_t> ft_w_q;      // [FT_INPUT][ft_hidden] (transposed)
    std::vector<int16_t> ft_bias_q;   // [ft_hidden]
    std::vector<int16_t> psqt_w;      // [FT_INPUT] in 1/16 cp units
    std::vector<int8_t>  h1_w_q;      // [h1_hidden][2 * ft_hidden]
    std::vector<int32_t> h1_bias_q;   // [h1_hidden]
    std::vector<int8_t>  h2_w_q;      // [h2_hidden][h1_hidden]
    std::vector<int32_t> h2_bias_q;   // [h2_hidden]
    std::vector<int8_t>  out_w_q;     // [h2_hidden]
    int32_t              out_bias_q = 0;

    // Runtime state (incrementally updated during search)
    std::vector<int32_t> acc[2];      // FT accumulators for RED / BLACK perspective
    int32_t              psqt_acc[2] = {0, 0};

    bool valid() const {
        if (version == 3) return ft_hidden > 0 && hidden > 0 && !ft_w.empty();
        if (version == 4) return ft_hidden > 0 && hidden > 0 && h2_hidden > 0 && !ft_w_q.empty();
        return false;
    }
};

// ---------------------------------------------------------------------------
// File format
// ---------------------------------------------------------------------------
//
// Version 3 (legacy):
//   char[8]  "JNNUE\0\0\0"
//   uint32   version = 3
//   uint32   ft_hidden, hidden, num_layers (=2), num_buckets (=16), num_squares (=63)
//   ...
//
// Version 4 (Stockfish-style SCReLU + PSQT, merged perspective hidden layers):
//   char[8]  "JNNUE\0\0\0"
//   uint32   version = 4
//   uint32   ft_hidden, h1_hidden, h2_hidden, num_buckets (=16), num_squares (=63)
//   uint32   qa (=128), qb (=64)
//   float32  eval_scale (centipawns, e.g. 400.0)
//   int16    ft_w_q    [FT_INPUT][ft_hidden]      (transposed)
//   int16    ft_bias_q [ft_hidden]
//   int16    psqt_w    [FT_INPUT]                 (1/16 cp units)
//   int8     h1_w_q    [h1_hidden][2 * ft_hidden]
//   int32    h1_bias_q [h1_hidden]
//   int8     h2_w_q    [h2_hidden][h1_hidden]
//   int32    h2_bias_q [h2_hidden]
//   int8     out_w_q   [h2_hidden]
//   int32    out_bias_q
//
// All scalars are little-endian.

inline bool nnue_load(const std::string& path, NnueNetwork& net) {
    net = NnueNetwork();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    struct Closer {
        std::FILE* f;
        ~Closer() { std::fclose(f); }
    } closer{f};

    auto read_raw = [&](void* dst, size_t n) {
        return std::fread(dst, 1, n, f) == n;
    };
    auto read_u32 = [&](uint32_t& v) { return read_raw(&v, 4); };

    char magic[8];
    if (!read_raw(magic, 8)) return false;
    if (std::memcmp(magic, "JNNUE\0\0\0", 8) != 0) return false;

    uint32_t version = 0;
    if (!read_u32(version)) return false;
    net.version = version;

    if (version == 3) {
        uint32_t buckets = 0, squares = 0;
        if (!read_u32(net.ft_hidden) || !read_u32(net.hidden) ||
            !read_u32(net.num_layers) || !read_u32(buckets) || !read_u32(squares))
            return false;
        if (buckets != NUM_BUCKETS || squares != NUM_SQ || net.num_layers != 2) return false;
        if (net.ft_hidden > 1024 || net.hidden > 1024) return false;

        net.h2_hidden = net.hidden;
        net.ft_w.resize(size_t(FT_INPUT) * net.ft_hidden);
        net.ft_scale.resize(net.ft_hidden);
        net.ft_bias.resize(net.ft_hidden);
        net.h_w[0].resize(size_t(net.hidden) * net.ft_hidden);
        net.h_scale[0].resize(net.hidden);
        net.h_bias[0].resize(net.hidden);
        net.h_w[1].resize(size_t(net.hidden) * net.hidden);
        net.h_scale[1].resize(net.hidden);
        net.h_bias[1].resize(net.hidden);
        net.out_w.resize(size_t(2) * net.hidden);
        net.out_scale = 0.f;
        net.out_bias = 0.f;

        if (!read_raw(net.ft_w.data(), net.ft_w.size())) return false;
        if (!read_raw(net.ft_scale.data(), net.ft_scale.size() * 4)) return false;
        if (!read_raw(net.ft_bias.data(), net.ft_bias.size() * 4)) return false;
        if (!read_raw(net.h_w[0].data(), net.h_w[0].size())) return false;
        if (!read_raw(net.h_scale[0].data(), net.h_scale[0].size() * 4)) return false;
        if (!read_raw(net.h_bias[0].data(), net.h_bias[0].size() * 4)) return false;
        if (!read_raw(net.h_w[1].data(), net.h_w[1].size())) return false;
        if (!read_raw(net.h_scale[1].data(), net.h_scale[1].size() * 4)) return false;
        if (!read_raw(net.h_bias[1].data(), net.h_bias[1].size() * 4)) return false;
        if (!read_raw(net.out_w.data(), net.out_w.size())) return false;
        if (!read_raw(&net.out_scale, 4)) return false;
        if (!read_raw(&net.out_bias, 4)) return false;

        net.acc[0].assign(net.ft_hidden, 0);
        net.acc[1].assign(net.ft_hidden, 0);
        net.psqt_acc[0] = net.psqt_acc[1] = 0;
        return true;
    }

    if (version == 4) {
        uint32_t buckets = 0, squares = 0;
        if (!read_u32(net.ft_hidden) || !read_u32(net.hidden) || !read_u32(net.h2_hidden) ||
            !read_u32(buckets) || !read_u32(squares) ||
            !read_u32(net.qa) || !read_u32(net.qb) || !read_raw(&net.eval_scale, 4))
            return false;
        if (buckets != NUM_BUCKETS || squares != NUM_SQ) return false;
        if (net.ft_hidden == 0 || net.ft_hidden > 1024 ||
            net.hidden == 0 || net.hidden > 512 ||
            net.h2_hidden == 0 || net.h2_hidden > 512 ||
            net.qa == 0 || net.qa > 128 || net.qb == 0)
            return false;

        net.ft_w_q.resize(size_t(FT_INPUT) * net.ft_hidden);
        net.ft_bias_q.resize(net.ft_hidden);
        net.psqt_w.resize(FT_INPUT);
        net.h1_w_q.resize(size_t(net.hidden) * (2 * net.ft_hidden));
        net.h1_bias_q.resize(net.hidden);
        net.h2_w_q.resize(size_t(net.h2_hidden) * net.hidden);
        net.h2_bias_q.resize(net.h2_hidden);
        net.out_w_q.resize(net.h2_hidden);
        net.out_bias_q = 0;

        if (!read_raw(net.ft_w_q.data(), net.ft_w_q.size() * 2)) return false;
        if (!read_raw(net.ft_bias_q.data(), net.ft_bias_q.size() * 2)) return false;
        if (!read_raw(net.psqt_w.data(), net.psqt_w.size() * 2)) return false;
        if (!read_raw(net.h1_w_q.data(), net.h1_w_q.size())) return false;
        if (!read_raw(net.h1_bias_q.data(), net.h1_bias_q.size() * 4)) return false;
        if (!read_raw(net.h2_w_q.data(), net.h2_w_q.size())) return false;
        if (!read_raw(net.h2_bias_q.data(), net.h2_bias_q.size() * 4)) return false;
        if (!read_raw(net.out_w_q.data(), net.out_w_q.size())) return false;
        if (!read_raw(&net.out_bias_q, 4)) return false;

        net.acc[0].assign(net.ft_hidden, 0);
        net.acc[1].assign(net.ft_hidden, 0);
        net.psqt_acc[0] = net.psqt_acc[1] = 0;
        return true;
    }

    return false;
}

// ---------------------------------------------------------------------------
// Inference
// ---------------------------------------------------------------------------

// Dot product of an int8 weight vector with a *non-negative* int8 activation
// vector (elements in [0, 127]), accumulated in int32.
inline int32_t dot_i8(const int8_t* w, const int8_t* x, int n) {
    int32_t sum = 0;
    int i = 0;
#if defined(__AVX2__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    for (; i + 64 <= n; i += 64) {
        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i + 32));
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i + 32));
        const __m256i t0 = _mm256_maddubs_epi16(x0, w0);   // 16 int16
        const __m256i t1 = _mm256_maddubs_epi16(x1, w1);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(t0, ones));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(t1, ones));
    }
    if (i + 32 <= n) {
        const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + i));
        const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i t = _mm256_maddubs_epi16(xv, wv);
        const __m256i lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(t));
        const __m256i hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(t, 1));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(lo, hi));
        i += 32;
    }
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    sum = _mm_cvtsi128_si32(s);
#elif defined(__ARM_NEON) || defined(__aarch64__)
    int32x4_t acc = vdupq_n_s32(0);
#if defined(__ARM_FEATURE_DOTPROD)
    for (; i + 16 <= n; i += 16) {
        const int8x16_t xv = vld1q_s8(x + i);
        const int8x16_t wv = vld1q_s8(w + i);
        acc = vdotq_s32(acc, wv, xv);
    }
#else
    for (; i + 16 <= n; i += 16) {
        const int8x16_t xv = vld1q_s8(x + i);
        const int8x16_t wv = vld1q_s8(w + i);
        const int16x8_t lo = vmull_s8(vget_low_s8(wv), vget_low_s8(xv));
        const int16x8_t hi = vmull_s8(vget_high_s8(wv), vget_high_s8(xv));
        acc = vpadalq_s16(acc, lo);
        acc = vpadalq_s16(acc, hi);
    }
#endif
#if defined(__aarch64__)
    sum = vaddvq_s32(acc);
#else
    int32_t tmp[4];
    vst1q_s32(tmp, acc);
    sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
#endif
#endif
    for (; i < n; ++i) sum += int32_t(w[i]) * int32_t(x[i]);
    return sum;
}

// round-to-nearest-even (matches torch.round) without a libm call.
inline int32_t fast_round(float v) {
#if defined(__SSE4_1__) || defined(__AVX__)
    return _mm_cvtss_si32(_mm_set_ss(v));
#else
    return int32_t(std::nearbyint(v));
#endif
}

// Add / remove the contribution of one piece to the two FT accumulators.
inline void nnue_add_piece(NnueNetwork& net, int sq, int piece, int sign) {
    const int f_red   = feature_index(sq, piece, RED);
    const int f_black = feature_index(sq, piece, BLACK);
    if (net.version == 4) {
        const int16_t* row_red   = net.ft_w_q.data() + size_t(f_red) * net.ft_hidden;
        const int16_t* row_black = net.ft_w_q.data() + size_t(f_black) * net.ft_hidden;
        int32_t* acc_r = net.acc[RED].data();
        int32_t* acc_b = net.acc[BLACK].data();
        const uint32_t FH = net.ft_hidden;
        uint32_t h = 0;
        if (sign > 0) {
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; h + 8 <= FH; h += 8) {
                int16x8_t rr = vld1q_s16(row_red + h);
                int16x8_t rb = vld1q_s16(row_black + h);
                vst1q_s32(acc_r + h,     vaddq_s32(vld1q_s32(acc_r + h),     vmovl_s16(vget_low_s16(rr))));
                vst1q_s32(acc_r + h + 4, vaddq_s32(vld1q_s32(acc_r + h + 4), vmovl_s16(vget_high_s16(rr))));
                vst1q_s32(acc_b + h,     vaddq_s32(vld1q_s32(acc_b + h),     vmovl_s16(vget_low_s16(rb))));
                vst1q_s32(acc_b + h + 4, vaddq_s32(vld1q_s32(acc_b + h + 4), vmovl_s16(vget_high_s16(rb))));
            }
#elif defined(__AVX2__)
            for (; h + 8 <= FH; h += 8) {
                __m256i rr = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row_red + h)));
                __m256i rb = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row_black + h)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_r + h), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_r + h)), rr));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_b + h), _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_b + h)), rb));
            }
#endif
            for (; h < FH; ++h) {
                acc_r[h] += row_red[h];
                acc_b[h] += row_black[h];
            }
            net.psqt_acc[RED]   += net.psqt_w[f_red];
            net.psqt_acc[BLACK] += net.psqt_w[f_black];
        } else {
#if defined(__ARM_NEON) || defined(__aarch64__)
            for (; h + 8 <= FH; h += 8) {
                int16x8_t rr = vld1q_s16(row_red + h);
                int16x8_t rb = vld1q_s16(row_black + h);
                vst1q_s32(acc_r + h,     vsubq_s32(vld1q_s32(acc_r + h),     vmovl_s16(vget_low_s16(rr))));
                vst1q_s32(acc_r + h + 4, vsubq_s32(vld1q_s32(acc_r + h + 4), vmovl_s16(vget_high_s16(rr))));
                vst1q_s32(acc_b + h,     vsubq_s32(vld1q_s32(acc_b + h),     vmovl_s16(vget_low_s16(rb))));
                vst1q_s32(acc_b + h + 4, vsubq_s32(vld1q_s32(acc_b + h + 4), vmovl_s16(vget_high_s16(rb))));
            }
#elif defined(__AVX2__)
            for (; h + 8 <= FH; h += 8) {
                __m256i rr = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row_red + h)));
                __m256i rb = _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row_black + h)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_r + h), _mm256_sub_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_r + h)), rr));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc_b + h), _mm256_sub_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc_b + h)), rb));
            }
#endif
            for (; h < FH; ++h) {
                acc_r[h] -= row_red[h];
                acc_b[h] -= row_black[h];
            }
            net.psqt_acc[RED]   -= net.psqt_w[f_red];
            net.psqt_acc[BLACK] -= net.psqt_w[f_black];
        }
        return;
    }

    const int8_t* row_red   = net.ft_w.data() + size_t(f_red) * net.ft_hidden;
    const int8_t* row_black = net.ft_w.data() + size_t(f_black) * net.ft_hidden;
    if (sign > 0) {
        for (uint32_t h = 0; h < net.ft_hidden; ++h) {
            net.acc[RED][h]   += row_red[h];
            net.acc[BLACK][h] += row_black[h];
        }
    } else {
        for (uint32_t h = 0; h < net.ft_hidden; ++h) {
            net.acc[RED][h]   -= row_red[h];
            net.acc[BLACK][h] -= row_black[h];
        }
    }
}

// Update the accumulators for a move that has just been made (or undone).
inline void nnue_move_piece(NnueNetwork& net, int from, int to,
                             int moved, int captured, bool forward) {
    if (forward) {
        if (captured) nnue_add_piece(net, to, captured, -1);
        nnue_add_piece(net, from, moved, -1);
        nnue_add_piece(net, to, moved, +1);
    } else {
        nnue_add_piece(net, to, moved, -1);
        nnue_add_piece(net, from, moved, +1);
        if (captured) nnue_add_piece(net, to, captured, +1);
    }
}

// Recompute both accumulators from scratch.
inline void nnue_refresh(NnueNetwork& net, const Position& pos) {
    if (net.version == 4) {
        for (uint32_t h = 0; h < net.ft_hidden; ++h) {
            net.acc[RED][h]   = net.ft_bias_q[h];
            net.acc[BLACK][h] = net.ft_bias_q[h];
        }
        net.psqt_acc[RED]   = 0;
        net.psqt_acc[BLACK] = 0;
    } else {
        std::fill(net.acc[RED].begin(), net.acc[RED].end(), 0);
        std::fill(net.acc[BLACK].begin(), net.acc[BLACK].end(), 0);
        net.psqt_acc[RED]   = 0;
        net.psqt_acc[BLACK] = 0;
    }
    for (int s = 0; s < NUM_SQ; ++s) {
        const int p = pos.board[s];
        if (p) nnue_add_piece(net, s, p, +1);
    }
}

struct NnueOutput {
    int8_t ft_red[512];
    int8_t ft_black[512];
    int8_t h0_red[512], h0_black[512];
    int8_t h1_red[512], h1_black[512];
};

inline int8_t clip127(int32_t v) {
    if (v < 0) return 0;
    if (v > 127) return 127;
    return int8_t(v);
}

// Squared Clipped ReLU in integer fixed point using fast bit-shift (zero sdiv):
//   for QA == 128: clamp(v, 0, 127)^2 >> 7 -> [0, 126] (exact int8)
//   fallback for other QA: clamp(v, 0, qa)^2 / qa.
inline int8_t screlu_shift7(int32_t v) {
    if (v <= 0) return 0;
    if (v >= 127) return 126;  // (127 * 127) >> 7 == 126
    return int8_t((v * v) >> 7);
}

inline int8_t screlu_q(int32_t v, int32_t qa) {
    if (qa == 128) return screlu_shift7(v);
    if (v <= 0) return 0;
    if (v >= qa) return int8_t(qa);
    return int8_t((v * v) / qa);
}

inline float nnue_forward_v4(const NnueNetwork& net, int stm) {
    const int FH = int(net.ft_hidden);
    const int H1 = int(net.hidden);
    const int H2 = int(net.h2_hidden);
    const int32_t QA = int32_t(net.qa);
    const int32_t QB = int32_t(net.qb);

    const int32_t* acc_us   = net.acc[stm].data();
    const int32_t* acc_them = net.acc[stm ^ 1].data();

    int8_t x0[2048];
    const bool fast_q = (QA == 128 && QB == 64);
    if (fast_q) {
        for (int h = 0; h < FH; ++h) {
            x0[h]      = screlu_shift7(acc_us[h]);
            x0[FH + h] = screlu_shift7(acc_them[h]);
        }
    } else {
        for (int h = 0; h < FH; ++h) {
            x0[h]      = screlu_q(acc_us[h], QA);
            x0[FH + h] = screlu_q(acc_them[h], QA);
        }
    }

    int8_t x1[512];
    const int in1 = 2 * FH;
    const int8_t* w1 = net.h1_w_q.data();
    if (fast_q) {
        for (int o = 0; o < H1; ++o) {
            const int32_t s = dot_i8(w1 + size_t(o) * in1, x0, in1) + net.h1_bias_q[o];
            x1[o] = (s > 0) ? screlu_shift7(s >> 6) : 0;
        }
    } else {
        for (int o = 0; o < H1; ++o) {
            const int32_t s = dot_i8(w1 + size_t(o) * in1, x0, in1) + net.h1_bias_q[o];
            x1[o] = (s > 0) ? screlu_q(s / QB, QA) : 0;
        }
    }

    int8_t x2[512];
    const int8_t* w2 = net.h2_w_q.data();
    if (fast_q) {
        for (int o = 0; o < H2; ++o) {
            const int32_t s = dot_i8(w2 + size_t(o) * H1, x1, H1) + net.h2_bias_q[o];
            x2[o] = (s > 0) ? screlu_shift7(s >> 6) : 0;
        }
    } else {
        for (int o = 0; o < H2; ++o) {
            const int32_t s = dot_i8(w2 + size_t(o) * H1, x1, H1) + net.h2_bias_q[o];
            x2[o] = (s > 0) ? screlu_q(s / QB, QA) : 0;
        }
    }

    const int32_t out_sum = dot_i8(net.out_w_q.data(), x2, H2) + net.out_bias_q;
    const float pos_cp  = (float(out_sum) / float(QA * QB)) * net.eval_scale;
    const float psqt_cp = float(net.psqt_acc[stm] - net.psqt_acc[stm ^ 1]) / 16.0f;
    return pos_cp + psqt_cp;
}

// Run the network forward and return the value from the side to move's view:
//   * version 3: raw value in roughly [-1, 1]
//   * version 4: calibrated centipawns directly
inline float nnue_forward(const NnueNetwork& net, int stm) {
    if (net.version == 4) return nnue_forward_v4(net, stm);

    const int FH = net.ft_hidden;
    const int H  = net.hidden;

    int8_t ft_red[1024], ft_black[1024];
    int8_t h0_red[1024], h0_black[1024];
    int8_t h1_red[1024], h1_black[1024];

    for (int h = 0; h < FH; ++h) {
        ft_red[h]   = clip127(fast_round(float(net.acc[RED][h])   * net.ft_scale[h] + net.ft_bias[h]));
        ft_black[h] = clip127(fast_round(float(net.acc[BLACK][h]) * net.ft_scale[h] + net.ft_bias[h]));
    }

    const int8_t* w0 = net.h_w[0].data();
    const int8_t* w1 = net.h_w[1].data();
    for (int o = 0; o < H; ++o) {
        h0_red[o]   = clip127(fast_round(float(dot_i8(w0 + size_t(o) * FH, ft_red, FH))   * net.h_scale[0][o] + net.h_bias[0][o]));
        h0_black[o] = clip127(fast_round(float(dot_i8(w0 + size_t(o) * FH, ft_black, FH)) * net.h_scale[0][o] + net.h_bias[0][o]));
    }
    for (int o = 0; o < H; ++o) {
        h1_red[o]   = clip127(fast_round(float(dot_i8(w1 + size_t(o) * H, h0_red, H))   * net.h_scale[1][o] + net.h_bias[1][o]));
        h1_black[o] = clip127(fast_round(float(dot_i8(w1 + size_t(o) * H, h0_black, H)) * net.h_scale[1][o] + net.h_bias[1][o]));
    }

    int8_t joint[2 * 1024];
    if (stm == RED) {
        std::memcpy(joint, h1_red, H);
        std::memcpy(joint + H, h1_black, H);
    } else {
        std::memcpy(joint, h1_black, H);
        std::memcpy(joint + H, h1_red, H);
    }
    const int32_t acc = dot_i8(net.out_w.data(), joint, 2 * H);
    return float(acc) * net.out_scale + net.out_bias;
}

// ---------------------------------------------------------------------------
// Evaluator abstraction: handcrafted or neural
// ---------------------------------------------------------------------------

struct Evaluator {
    NnueNetwork net;  // invalid => use the handcrafted evaluation

    // Legacy v3 networks output values in [-1, 1] and are scaled by
    // 1000 * value_scale (default 10.0).  Version 4 Stockfish networks output
    // calibrated centipawns directly, so value_scale_override=false uses 1.0.
    float value_scale = 10.0f;
    bool  value_scale_override = false;

    bool uses_nnue() const { return net.valid(); }

    int stm_ = RED;
    int piece_count_[2] = {0, 0};

    int eval(const Position& pos) {
        if (uses_nnue()) {
            refresh(pos);
            return eval_cached(pos);
        }
        return jungle::evaluate(pos);
    }

    int eval_cached(const Position& pos) {
        if (!uses_nnue()) return jungle::evaluate(pos);
        if (piece_count_[stm_] == 0) return -STUCK_SCORE;
        if (piece_count_[stm_ ^ 1] == 0) return STUCK_SCORE;
        return forward_value();
    }

    void refresh(const Position& pos) {
        if (!uses_nnue()) return;
        nnue_refresh(net, pos);
        stm_ = pos.stm;
        piece_count_[RED] = 0;
        piece_count_[BLACK] = 0;
        for (int s = 0; s < NUM_SQ; ++s) {
            const int p = pos.board[s];
            if (p) ++piece_count_[piece_color(p)];
        }
    }

    void on_move(int from, int to, int moved, int captured, bool forward) {
        if (!uses_nnue()) return;
        nnue_move_piece(net, from, to, moved, captured, forward);
        if (captured) {
            piece_count_[piece_color(captured)] += forward ? -1 : +1;
        }
        stm_ ^= 1;
    }

    int forward_value() const {
        const float v = nnue_forward(net, stm_);
        if (net.version == 4) {
            const float sc = value_scale_override ? value_scale : 1.0f;
            int cp = int(std::lround(v * sc));
            // Clamp away from STUCK_SCORE / MATE_SCORE so static eval never
            // masquerades as a mate or no-moves terminal score.
            if (cp > 15000) cp = 15000;
            if (cp < -15000) cp = -15000;
            return cp;
        }
        return int(std::lround(v * 1000.0f * value_scale));
    }
};

}  // namespace jungle
