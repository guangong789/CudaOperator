#pragma once

#include <cuda_runtime_api.h>

// FP32 MHA decode, contiguous Q/O [1,H,1,64], K/V [1,H,capacity,64].
// 0 < kv_len <= capacity. The visible prefix includes the current token.
// Pass device pointers at the view origin; output must not overlap inputs.
// Caller orders buffer lifetime and dependencies on stream.
void launch_flash_attention_decode_v1(
    const float* q, const float* k_cache, const float* v_cache, float* output,
    int num_heads, int kv_len, int capacity, cudaStream_t stream);

void launch_flash_attention_decode_v2(
    const float* q, const float* k_cache, const float* v_cache, float* output,
    int num_heads, int kv_len, int capacity, cudaStream_t stream);
