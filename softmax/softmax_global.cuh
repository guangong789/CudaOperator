#pragma once

#include <float.h>
#include <cuda_runtime.h>

#include <softmax_api.cuh>

#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4 *>(&(pointer))[0])

#if defined(SOFTMAX_TEST_M) && defined(SOFTMAX_TEST_N)
constexpr int M{SOFTMAX_TEST_M};
constexpr int N{SOFTMAX_TEST_N};
#else
constexpr int M{4096};
constexpr int N{1024};
#endif

__device__ __forceinline__ float warpReduceMax(float val) {
    for (int stride = 16; stride > 0; stride >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, stride));
    }
    return val;
}

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int stride = 16; stride > 0; stride >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, stride);
    }
    return val;
}

struct Pair {
    float m;
    float s;
};

__device__ __forceinline__ Pair merge(Pair a, Pair b) {
    Pair out;
    out.m = fmaxf(a.m, b.m);
    out.s = a.s * expf(a.m - out.m) + b.s * expf(b.m - out.m);

    return out;
}

/*
x0, x1, x2

m0: x0
s0: exp(x0 - m0)

m1: max(m0, x1)
s1: exp(x0 - m1) + exp(x1 - m1)
    = exp(x0 - m0 + m0 - m1) + exp(x1 - m1)
    = s0 * exp(m0 - m1) + exp(x1 - m1)

m2: max(m1, x2)
s2: exp(x0 - m1 + m1 - m2) + exp(x1 - m1 + m1 - m2) + exp(x2 - m2)
    = (exp(x0 - m1) + exp(x1 - m1)) * exp(m1 - m2) + exp(x2 - m2)
    = s1 * exp(m1 - m2) + exp(x2 - m2)

S(n) = S(n-1) * exp(MAX(n-1) - MAX(n)) + exp(n - MAX(n))
*/

__device__ __forceinline__ Pair warpReduceOnline(float m, float s){
    for (int stride = 16; stride > 0; stride >>= 1) {
        float m_peer = __shfl_down_sync(0xffffffff, m, stride);
        float s_peer = __shfl_down_sync(0xffffffff, s, stride);

        Pair out = merge({m,s}, {m_peer,s_peer});
        m = out.m;
        s = out.s;
    }
    return {m, s};
}
