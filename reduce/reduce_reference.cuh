#pragma once

#include <cmath>

#include <reduce_global.cuh>

constexpr float REDUCE_ABS_TOLERANCE = 0.005f;

inline void reduce_cpu(int tpb, const float* input, float* res) {
    const int BLOCK_NUM = N_PADDED / tpb;
    for (int i = 0; i < BLOCK_NUM; ++i) {
        float cur = 0.0f;
        for (int j = 0; j < tpb; ++j) {
            cur += input[i * tpb + j];
        }
        res[i] = cur;
    }
}

inline bool check(const float* output, const float* res, int n) {
    for (int i = 0; i < n; ++i) {
        if (std::abs(output[i] - res[i]) > REDUCE_ABS_TOLERANCE) {
            return false;
        }
    }
    return true;
}
