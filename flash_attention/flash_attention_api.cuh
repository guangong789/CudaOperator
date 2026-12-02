#pragma once

#include <cuda_runtime_api.h>

// FP32 forward. Q, K, V and output are contiguous [B, H, N, D].
void launch_flash_attention_v0(
    const float* q,
    const float* k,
    const float* v,
    float* output,
    int batch_size,
    int head_num,
    int seq_len,
    int head_dim,
    bool causal = false,
    cudaStream_t stream = nullptr
);
