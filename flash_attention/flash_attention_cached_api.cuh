#pragma once

#include <cuda_runtime_api.h>

// FP32 causal MHA, B=1, D=64. Contiguous Q/O [1,H,T,64], K/V [1,H,C,64].
// 0 < T <= L <= C, T == L (prefill) or T == 1 (decode). Query i is at L-T+i.
// Pass device pointers at the view origin. Output must not overlap inputs.
// Caller owns the buffers and orders their lifetime on the supplied stream.
void launch_flash_attention_cached(
    const float* q, const float* k_cache, const float* v_cache, float* output,
    int num_heads, int q_len, int kv_len, int capacity, cudaStream_t stream
);
