#pragma once

#include <cuda_runtime_api.h>

// FP32 self-attention forward. Q, K, V, and output are contiguous device buffers
// of shape [B, H, N, D]. Keep output separate from the inputs.
// Dimensions are positive. B * H must fit in an int and the grid's x dimension.
// Each version needs 320 * D bytes of dynamic shared memory per block.
// With causal enabled, a query attends to keys up to and including its row.
// The launcher allocates and frees temporary storage in stream order and enqueues
// the kernel on stream. The device must support stream-ordered allocation.
// Callers handle completion. Workspace and launch errors throw std::runtime_error.
void launch_flash_attention_v0(
    const float* q, const float* k, const float* v, float* output,
    int batch_size, int head_num, int seq_len, int head_dim,
    bool causal = false, cudaStream_t stream = nullptr
);

void launch_flash_attention_v1(
    const float* q, const float* k, const float* v, float* output,
    int batch_size, int head_num, int seq_len, int head_dim,
    bool causal, cudaStream_t stream = nullptr
);

inline constexpr int FLASH_ATTENTION_V2_HEAD_DIM{64};
inline constexpr int FLASH_ATTENTION_V2_BLOCK_Q{16};

// D64 uses a 2D Q-tile grid and no temporary workspace. Other D use v1.
void launch_flash_attention_v2(
    const float* q, const float* k, const float* v, float* output,
    int batch_size, int head_num, int seq_len, int head_dim,
    bool causal, cudaStream_t stream = nullptr
);
