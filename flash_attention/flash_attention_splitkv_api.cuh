#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

// S=1 dispatches directly to C1-V2 (no workspace). Otherwise the caller supplies
// H*S*66 floats: acc[H,S,64] followed by stats[H,S,2] = (maximum, normalizer).
size_t flash_attention_splitkv_workspace_bytes(int num_heads, int num_splits);

// FP32 decode. Contiguous Q/O [1,H,1,64], K/V [1,H,capacity,64].
// 0 < kv_len <= capacity includes the current token. 1 <= S <= 32.
// H <= 65535 for the two-stage grid. All used views must be float-aligned.
// Output and workspace must be disjoint from each other and from inputs.
// Caller guarantees device accessibility, actual allocation extents and lifetime,
// and exclusive workspace use until merge completes (same-stream reuse is ordered).
void launch_flash_attention_splitkv(
    const float* q, const float* k_cache, const float* v_cache, float* output,
    float* workspace, size_t workspace_bytes, int num_heads, int kv_len,
    int capacity, int num_splits, cudaStream_t stream);

// Component entry points for validation and timing. S >= 2. Merge consumes a
// complete workspace with at least one nonempty partition per head.
namespace splitkv {
    void launch_partial(const float* q, const float* k, const float* v,
                        float* workspace, size_t bytes, int heads, int length,
                        int capacity, int splits, cudaStream_t stream);
    void launch_merge(const float* workspace, size_t bytes, float* output,
                      int heads, int splits, cudaStream_t stream);
}
