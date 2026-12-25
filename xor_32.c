/* ************************************************************************** */
/*                                                                            */
/*                        ______                                              */
/*                     .-"      "-.                                           */
/*                    /            \                                          */
/*        _          |              |          _                              */
/*       ( \         |,  .-.  .-.  ,|         / )                             */
/*        > "=._     | )(__/  \__)( |     _.=" <                              */
/*       (_/"=._"=._ |/     /\     \| _.="_.="\_)                             */
/*              "=._ (_     ^^     _)"_.="                                    */
/*                  "=\__|IIIIII|__/="                                        */
/*                 _.="| \IIIIII/ |"=._                                       */
/*       _     _.="_.="\          /"=._"=._     _                             */
/*      ( \_.="_.="     `--------`     "=._"=._/ )                            */
/*       > _.="                            "=._ <                             */
/*      (_/                                    \_)                            */
/*                                                                            */
/*      Filename: xor_32.c                                                    */
/*      By: espadara <espadara@pirate.capn.gg>                                */
/*      Created: 2025/11/24 09:00:39 by espadara                              */
/*      Updated: 2026/12/25 11:45:00 by espadara                              */
/*                                                                            */
/* ************************************************************************** */

#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INPUT_NEURONS  2u
#define HIDDEN_NEURONS 64u
#define OUTPUT_NEURONS 1u
#define BATCH_SIZE     4u
#define EPOCHS         100042u /* The Pirate's number */
#define LEARNING_RATE  4.0f    /* True MSE gradient scale (equiv. to SSE lr=1.0) */
#define LOG_INTERVAL   2000u
#define RNG_SEED       69u     /* Nice */
#define ARENA_ALIGN    64u     /* 64-byte cache-line & AVX-512 alignment */

/* --- MATRIX ENGINE --- */

typedef struct {
    size_t rows;
    size_t cols;
    float *es;
} Mat;

typedef struct {
    size_t rows;
    size_t cols;
    const float *es;
} MatView;

static inline MatView mat_view(Mat m) {
    MatView v = {m.rows, m.cols, m.es};
    return v;
}

static inline float *mat_at(Mat m, size_t i, size_t j) {
    assert(m.es != NULL);
    assert(i < m.rows && j < m.cols);
    return &m.es[i * m.cols + j];
}

static bool safe_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) {
        return false;
    }
    *out = a * b;
    return true;
}

static bool safe_add_size(size_t a, size_t b, size_t *out) {
    if (a > SIZE_MAX - b) {
        return false;
    }
    *out = a + b;
    return true;
}

static bool safe_align_up(size_t n, size_t align, size_t *out) {
    assert(align > 0u && (align & (align - 1u)) == 0u);
    if (n > SIZE_MAX - (align - 1u)) {
        return false;
    }
    *out = (n + (align - 1u)) & ~(align - 1u);
    return true;
}

static void mat_rand_xavier(Mat m) {
    assert(m.es != NULL);
    assert(m.rows > 0u && m.cols > 0u);
    const float limit = sqrtf(6.0f / (float)(m.rows + m.cols));
    const size_t n = m.rows * m.cols;
    for (size_t i = 0u; i < n; ++i) {
        double u = ((double)rand() / (double)RAND_MAX) * 2.0 - 1.0;
        m.es[i] = (float)u * limit;
    }
}

/*
 * Exact float32 Sigmoid (~1 ULP, max abs error 1.19e-7 on [-100, 100]) in pure
 * ISO C99. Evaluates 1 / (1 + 2^(-x * log2(e))) using branchless integer-domain
 * range clamping (no trapping FP compares, safe under -O3 and -ffast-math) and
 * a degree-5 Chebyshev/minimax polynomial for 2^f on [-0.5, 0.5] (Estrin's
 * scheme), allowing full SSE2 / AVX2 / AVX-512 auto-vectorization without libm
 * errno stalls.
 */
static inline float fast_sigmoid(float x) {
    float y = x * (-1.44269504088896341f);
    uint32_t u = 0u;
    memcpy(&u, &y, sizeof(u));
    int32_t mag = (int32_t)(u & 0x7fffffffu);
    if (mag > 0x42fc0000) {
        mag = 0x42fc0000; /* Clamp |y| to 126.0f: no overflow/underflow/subnormals */
    }
    u = (u & 0x80000000u) | (uint32_t)mag;
    memcpy(&y, &u, sizeof(y));

    int32_t k_biased = (int32_t)(y + 127.5f);
    float f = y - (float)(k_biased - 127);

    float f2 = f * f;
    float p01 = 1.0f + 0.693147188f * f;
    float p23 = 0.240221075f + 0.0555035711f * f;
    float p45 = 0.00967603192f + 0.00133908634f * f;
    float p = p01 + f2 * (p23 + f2 * p45);

    uint32_t pow2_bits = (uint32_t)k_biased << 23;
    float pow2 = 0.0f;
    memcpy(&pow2, &pow2_bits, sizeof(pow2));
    return 1.0f / (1.0f + p * pow2);
}

static inline void dot_bias_sig_impl(size_t M, size_t N, size_t K,
                                     float * restrict d,
                                     const float * restrict ae,
                                     const float * restrict be,
                                     const float * restrict bi) {
    if (N == 1u) {
        const float b0 = bi[0];
        for (size_t i = 0u; i < M; ++i) {
            const float * restrict ar = ae + i * K;
            float acc[16] = {0.0f};
            size_t k = 0u;
            for (; k + 15u < K; k += 16u) {
                for (size_t l = 0u; l < 16u; ++l) {
                    acc[l] += ar[k + l] * be[k + l];
                }
            }
            float sum = b0;
            for (size_t l = 0u; l < 16u; ++l) {
                sum += acc[l];
            }
            for (; k < K; ++k) {
                sum += ar[k] * be[k];
            }
            d[i] = sum;
        }
        for (size_t i = 0u; i < M; ++i) {
            d[i] = fast_sigmoid(d[i]);
        }
        return;
    }

    if (K == 2u) {
        const float * restrict b0 = be;
        const float * restrict b1 = be + N;
        for (size_t i = 0u; i < M; ++i) {
            float * restrict dr = d + i * N;
            const float a0 = ae[i * 2u + 0u];
            const float a1 = ae[i * 2u + 1u];
            for (size_t j = 0u; j < N; ++j) {
                dr[j] = fast_sigmoid(bi[j] + a0 * b0[j] + a1 * b1[j]);
            }
        }
        return;
    }

    /* General cache-friendly i-k-j matrix multiply + bias + sigmoid */
    for (size_t i = 0u; i < M; ++i) {
        float * restrict dr = d + i * N;
        for (size_t j = 0u; j < N; ++j) {
            dr[j] = bi[j];
        }
        for (size_t k = 0u; k < K; ++k) {
            const float aik = ae[i * K + k];
            const float * restrict br = be + k * N;
            for (size_t j = 0u; j < N; ++j) {
                dr[j] += aik * br[j];
            }
        }
        for (size_t j = 0u; j < N; ++j) {
            dr[j] = fast_sigmoid(dr[j]);
        }
    }
}

static inline void mat_dot_bias_sig(Mat dst, MatView a, MatView b, MatView bias) {
    assert(dst.es != NULL && a.es != NULL && b.es != NULL && bias.es != NULL);
    assert(a.cols == b.rows && dst.rows == a.rows && dst.cols == b.cols);
    assert(bias.rows == 1u && bias.cols == dst.cols);
    assert(dst.es != a.es && dst.es != b.es && dst.es != bias.es);
    dot_bias_sig_impl(dst.rows, dst.cols, a.cols, dst.es, a.es, b.es, bias.es);
}

/* --- NETWORK --- */

typedef struct {
    void *arena_raw;
    Mat w1, b1, w2, b2; /* Parameters */
    Mat a1, a2;         /* Batched activation cache */
} Xor;

static bool xor_alloc(Xor *m) {
    assert(m != NULL);
    memset(m, 0, sizeof(*m));

    /* Input (2) -> Hidden (HIDDEN_NEURONS) -> Output (1), batched over BATCH_SIZE */
    const size_t align_floats = ARENA_ALIGN / sizeof(float);
    size_t s_w1 = 0u, s_b1 = 0u, s_w2 = 0u, s_b2 = 0u, s_a1 = 0u, s_a2 = 0u;
    size_t tmp = 0u, total_floats = 0u, total_bytes = 0u;

    if (!safe_mul_size(INPUT_NEURONS, HIDDEN_NEURONS, &tmp) || !safe_align_up(tmp, align_floats, &s_w1) ||
        !safe_align_up(HIDDEN_NEURONS, align_floats, &s_b1) ||
        !safe_mul_size(HIDDEN_NEURONS, OUTPUT_NEURONS, &tmp) || !safe_align_up(tmp, align_floats, &s_w2) ||
        !safe_align_up(OUTPUT_NEURONS, align_floats, &s_b2) ||
        !safe_mul_size(BATCH_SIZE, HIDDEN_NEURONS, &tmp) || !safe_align_up(tmp, align_floats, &s_a1) ||
        !safe_mul_size(BATCH_SIZE, OUTPUT_NEURONS, &tmp) || !safe_align_up(tmp, align_floats, &s_a2) ||
        !safe_add_size(total_floats, s_w1, &total_floats) ||
        !safe_add_size(total_floats, s_b1, &total_floats) ||
        !safe_add_size(total_floats, s_w2, &total_floats) ||
        !safe_add_size(total_floats, s_b2, &total_floats) ||
        !safe_add_size(total_floats, s_a1, &total_floats) ||
        !safe_add_size(total_floats, s_a2, &total_floats) ||
        !safe_mul_size(total_floats, sizeof(float), &total_bytes) ||
        total_bytes > SIZE_MAX - ARENA_ALIGN) {
        return false;
    }

    m->arena_raw = calloc(1u, total_bytes + ARENA_ALIGN);
    if (m->arena_raw == NULL) {
        return false;
    }

    uintptr_t raw_addr = (uintptr_t)m->arena_raw;
    uintptr_t aligned_addr = (raw_addr + (ARENA_ALIGN - 1u)) & ~((uintptr_t)ARENA_ALIGN - 1u);
    float *p = (float *)aligned_addr;

    m->w1 = (Mat){INPUT_NEURONS, HIDDEN_NEURONS, p};  p += s_w1;
    m->b1 = (Mat){1u, HIDDEN_NEURONS, p};             p += s_b1;
    m->w2 = (Mat){HIDDEN_NEURONS, OUTPUT_NEURONS, p}; p += s_w2;
    m->b2 = (Mat){1u, OUTPUT_NEURONS, p};             p += s_b2;
    m->a1 = (Mat){BATCH_SIZE, HIDDEN_NEURONS, p};     p += s_a1;
    m->a2 = (Mat){BATCH_SIZE, OUTPUT_NEURONS, p};

    /* Xavier/Glorot uniform weights; biases start at zero (already calloc'd) */
    mat_rand_xavier(m->w1);
    mat_rand_xavier(m->w2);
    return true;
}

static void xor_free(Xor *m) {
    assert(m != NULL);
    free(m->arena_raw);
    memset(m, 0, sizeof(*m));
}

static inline void forward_batch(Xor *m, MatView x) {
    assert(m != NULL);
    mat_dot_bias_sig(m->a1, x, mat_view(m->w1), mat_view(m->b1));
    mat_dot_bias_sig(m->a2, mat_view(m->a1), mat_view(m->w2), mat_view(m->b2));
}

/*
 * Batched backpropagation fused with in-place SGD update.
 * Accumulates batch-averaged MSE gradients in registers per hidden neuron
 * (zero gradient-buffer round-trips, zero memset clears) and pre-folds the
 * learning rate into output deltas to eliminate 256 scalar multiplies/epoch.
 */
static inline float backprop_and_update(Xor *m, MatView x, MatView targets, float rate) {
    assert(m != NULL && x.es != NULL && targets.es != NULL);
    assert(x.rows == BATCH_SIZE && x.cols == INPUT_NEURONS);
    assert(targets.rows == BATCH_SIZE && targets.cols == OUTPUT_NEURONS);
    assert(m->w1.rows == INPUT_NEURONS && m->w1.cols == HIDDEN_NEURONS);
    assert(m->b1.rows == 1u && m->b1.cols == HIDDEN_NEURONS);
    assert(m->w2.rows == HIDDEN_NEURONS && m->w2.cols == OUTPUT_NEURONS);
    assert(m->b2.rows == 1u && m->b2.cols == OUTPUT_NEURONS);
    assert(m->a1.rows == BATCH_SIZE && m->a1.cols == HIDDEN_NEURONS);
    assert(m->a2.rows == BATCH_SIZE && m->a2.cols == OUTPUT_NEURONS);

    const float inv_b = 1.0f / (float)BATCH_SIZE;
    const float lr_grad_scale = rate * (2.0f * inv_b);

    float sd2[BATCH_SIZE];
    float mse = 0.0f;
    float db2_sum = 0.0f;
    for (size_t s = 0u; s < BATCH_SIZE; ++s) {
        float y = m->a2.es[s];
        float err = y - targets.es[s];
        mse += err * err;
        float g = lr_grad_scale * err * (y * (1.0f - y));
        sd2[s] = g;
        db2_sum += g;
    }
    m->b2.es[0] -= db2_sum;

    float * restrict w2 = m->w2.es;
    float * restrict w1_0 = m->w1.es;
    float * restrict w1_1 = m->w1.es + HIDDEN_NEURONS;
    float * restrict b1 = m->b1.es;
    const float * restrict a1 = m->a1.es;
    const float * restrict xe = x.es;

    for (size_t i = 0u; i < HIDDEN_NEURONS; ++i) {
        float w2i = w2[i];
        float g_w2 = 0.0f;
        float g_w1_0 = 0.0f;
        float g_w1_1 = 0.0f;
        float g_b1 = 0.0f;

        for (size_t s = 0u; s < BATCH_SIZE; ++s) {
            float val = a1[s * HIDDEN_NEURONS + i];
            float og = sd2[s];
            g_w2 += val * og;
            float hg = (og * w2i) * (val * (1.0f - val));
            g_w1_0 += xe[s * INPUT_NEURONS + 0u] * hg;
            g_w1_1 += xe[s * INPUT_NEURONS + 1u] * hg;
            g_b1 += hg;
        }

        w2[i] = w2i - g_w2;
        w1_0[i] -= g_w1_0;
        w1_1[i] -= g_w1_1;
        b1[i] -= g_b1;
    }

    return mse * inv_b;
}

int main(void) {
    srand(RNG_SEED);

    Xor m;
    if (!xor_alloc(&m)) {
        fprintf(stderr, "Error: failed to allocate neural network arena.\n");
        return EXIT_FAILURE;
    }

    static const float x_data[BATCH_SIZE * INPUT_NEURONS] = {
        0.0f, 0.0f,
        0.0f, 1.0f,
        1.0f, 0.0f,
        1.0f, 1.0f
    };
    static const float y_data[BATCH_SIZE * OUTPUT_NEURONS] = {
        0.0f, 1.0f, 1.0f, 0.0f
    };
    const MatView x = {BATCH_SIZE, INPUT_NEURONS, x_data};
    const MatView y = {BATCH_SIZE, OUTPUT_NEURONS, y_data};

    printf("Training %u-Neuron Behemoth...\n", HIDDEN_NEURONS);
    for (size_t i = 0u; i < EPOCHS; ++i) {
        forward_batch(&m, x);
        float mse = backprop_and_update(&m, x, y, LEARNING_RATE);
        if (i % LOG_INTERVAL == 0u || i == EPOCHS - 1u) {
            printf("Epoch %6zu | MSE: %.6f\n", i, (double)mse);
        }
    }

    forward_batch(&m, x);
    float final_mse = 0.0f;
    printf("\n--- Results (The %u Neurons have spoken) ---\n", HIDDEN_NEURONS);
    for (size_t j = 0u; j < BATCH_SIZE; ++j) {
        float pred = *mat_at(m.a2, j, 0u);
        float err = pred - y_data[j];
        final_mse += err * err;
        printf("%.0f ^ %.0f = %f\n",
               (double)x_data[j * INPUT_NEURONS + 0u],
               (double)x_data[j * INPUT_NEURONS + 1u],
               (double)pred);
    }
    printf("Final MSE: %.8f\n", (double)(final_mse / (float)BATCH_SIZE));

    xor_free(&m);
    return EXIT_SUCCESS;
}
