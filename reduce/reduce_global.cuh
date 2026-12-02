#pragma once

#include <cuda_runtime.h>

#include <reduce_api.cuh>

#define FETCH_FLOAT4(pointer) (reinterpret_cast<const float4*>(pointer)[0])

#ifdef REDUCE_TEST_N
constexpr int N = REDUCE_TEST_N;
static_assert(N > 0);
#else
constexpr int N = 67108864;
#endif
constexpr int THREAD_PER_BLOCK = 256;
constexpr int NUM_PER_THREAD = 8;

constexpr int ALIGNMENT = 1024 * THREAD_PER_BLOCK;
constexpr int N_PADDED = ((N + ALIGNMENT - 1) / ALIGNMENT) * ALIGNMENT;

__device__ inline void reduce_shared_last_warp(float* shared, int lane) {
    #pragma unroll
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (lane < stride) {
            shared[lane] += shared[lane + stride];
        }
        __syncwarp();
    }
}
