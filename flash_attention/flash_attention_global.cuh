#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <float.h>
#include <limits>
#include <vector>

#include <flash_attention_api.cuh>

constexpr int FA_BATCH_SIZE{1};
constexpr int FA_HEAD_NUM{2};
constexpr int FA_SEQ_LEN{256};
constexpr int FA_HEAD_DIM{64};

inline void random_tensor(float* tensor, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        tensor[i] = 2.0f * static_cast<float>(drand48()) - 1.0f;
    }
}

/*
x0, x1, x2
v0, v1

m0: x0
s0: exp(x0 - m0)
o0: (exp(x0 - m0) / s0) * v0

m1: max(m0, x1)
s1: exp(x0 - m1) + exp(x1 - m1)
    = exp(x0 - m0 + m0 - m1) + exp(x1 - m1)
    = s0 * exp(m0 - m1) + exp(x1 - m1)
o1: (exp(x0 - m1) / s1) * v0 + (exp(x1 - m1) / s1) * v1
    = ((s0 * exp(x0 - m0) * exp(m0 - m1)) / (s0 * s1)) * v0 + (exp(x1 - m1) / s1) * v1
    = ((s0 * exp(m0 - m1)) / s1) * o0 + (exp(x1 - m1) / s1) * v1

m2: max(m1, x2)
s2: exp(x0 - m1 + m1 - m2) + exp(x1 - m1 + m1 - m2) + exp(x2 - m2)
    = (exp(x0 - m1) + exp(x1 - m1)) * exp(m1 - m2) + exp(x2 - m2)
    = s1 * exp(m1 - m2) + exp(x2 - m2)

S(n) = S(n-1) * exp(MAX(n-1) - MAX(n)) + exp(n - MAX(n))
O(n) = ((S(n-1) * exp(MAX(n-1) - MAX(n))) / S(n)) * O(n-1) + ((exp(n - MAX(n))) / S(n)) * V(n)
*/

inline void flash_attention_cpu(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    int batch_size,
    int head_num,
    int seq_len,
    int head_dim,
    bool causal
) {
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    std::vector<float> scores(seq_len);

    for (int bh = 0; bh < batch_size * head_num; ++bh) {  // batch & head
        for (int row = 0; row < seq_len; ++row) {
            float row_max = -FLT_MAX;

            for (int col = 0; col < seq_len; ++col) {
                if (causal && col > row) {
                    scores[col] = -FLT_MAX;
                    continue;
                }

                float score = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    size_t q_idx = (static_cast<size_t>(bh) * seq_len + row) * head_dim + d;
                    size_t k_idx = (static_cast<size_t>(bh) * seq_len + col) * head_dim + d;
                    score += q[q_idx] * k[k_idx];
                }
                scores[col] = score * scale;
                row_max = fmaxf(row_max, scores[col]);
            }

            float row_sum = 0.0f;
            for (int col = 0; col < seq_len; ++col) {
                float probability = (causal && col > row) ? 0.0f : expf(scores[col] - row_max);
                scores[col] = probability;
                row_sum += probability;
            }

            for (int d = 0; d < head_dim; ++d) {
                float value = 0.0f;
                for (int col = 0; col < seq_len; ++col) {
                    size_t v_idx = (static_cast<size_t>(bh) * seq_len + col) * head_dim + d;
                    value += scores[col] * v[v_idx];
                }
                size_t o_idx = (static_cast<size_t>(bh) * seq_len + row) * head_dim + d;
                output[o_idx] = value / row_sum;
            }
        }
    }
}

inline bool flash_attention_cmp(
    const float* gpu,
    const float* ref,
    size_t size,
    float atol = 2e-4f,
    float rtol = 2e-3f
) {
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    size_t worst_idx = 0;
    size_t bad_count = 0;
    size_t nonfinite_count = 0;

    for (size_t i = 0; i < size; ++i) {
        if (!std::isfinite(gpu[i]) || !std::isfinite(ref[i])) {
            ++nonfinite_count;
            ++bad_count;
            if (bad_count <= 10) {
                printf("NONFINITE [%zu] gpu=%e ref=%e\n", i, gpu[i], ref[i]);
            }
            continue;
        }

        const float abs_err = fabsf(gpu[i] - ref[i]);
        const float rel_err = abs_err / (fabsf(ref[i]) + 1e-12f);
        const float tol = atol + rtol * fabsf(ref[i]);

        if (abs_err > max_abs_err) {
            max_abs_err = abs_err;
            worst_idx = i;
        }
        max_rel_err = std::max(max_rel_err, rel_err);

        if (abs_err > tol) {
            ++bad_count;
            if (bad_count <= 10) {
                printf("[%zu] gpu=%e ref=%e abs=%e rel=%e\n",
                    i, gpu[i], ref[i], abs_err, rel_err);
            }
        }
    }

    printf("RESULT %s\n", bad_count == 0 ? "PASS" : "FAIL");
    printf("MAX_ABS %.8e\n", nonfinite_count ? std::numeric_limits<float>::infinity() : max_abs_err);
    printf("MAX_REL %.8e\n", nonfinite_count ? std::numeric_limits<float>::infinity() : max_rel_err);
    printf("BAD_COUNT %zu\n", bad_count);
    printf("NONFINITE_COUNT %zu\n", nonfinite_count);
    if (bad_count > nonfinite_count) {
        printf("WORST_INDEX %zu\n", worst_idx);
    }

    return bad_count == 0;
}
