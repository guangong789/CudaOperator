#include <limits>
#include <stdexcept>

#include <cuda_runtime.h>

#include <flash_attention_api.cuh>

namespace {
    constexpr int WARP_SIZE{32};
    constexpr int GROUP_SIZE{8};
    constexpr int GROUPS_PER_WARP = WARP_SIZE / GROUP_SIZE;
    constexpr int BLOCK_Q{16};
    constexpr int BLOCK_K{32};
    constexpr int THREADS_PER_BLOCK{128};
    static_assert(BLOCK_Q * GROUP_SIZE == THREADS_PER_BLOCK);

    __host__ __device__ constexpr int q_swizzle(int row, int column, int head_dim) {
        const int physical = head_dim % WARP_SIZE == 0
            ? column ^ ((row & (GROUPS_PER_WARP - 1)) * GROUP_SIZE)
            : column;
        return row * head_dim + physical;
    }

    constexpr bool q_layout_is_permutation(int head_dim) {
        for (int row = 0; row < BLOCK_Q; ++row) {
            const int base = row * head_dim;
            for (int column = 0; column < head_dim; ++column) {
                const int physical = q_swizzle(row, column, head_dim) - base;
                if (physical < 0 || physical >= head_dim ||
                    q_swizzle(row, physical, head_dim) != base + column) {
                    return false;
                }
            }
        }
        return true;
    }

    static_assert(q_layout_is_permutation(7) && q_layout_is_permutation(32) &&
        q_layout_is_permutation(63) && q_layout_is_permutation(64) &&
        q_layout_is_permutation(65) && q_layout_is_permutation(96) && q_layout_is_permutation(128));
}

template <int BLOCK_Q, int BLOCK_K>
__global__ void flash_attention_v1(
    const float* q, const float* k, const float* v,
    float* output, float* row_max, float* row_sum,
    int seq_len, int head_dim, bool causal
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const int r = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;
    const int group_base = ((tid % WARP_SIZE) / GROUP_SIZE) * GROUP_SIZE;
    const unsigned int shuffle_mask = 0xffu << group_base;
    const size_t head_row_offset = static_cast<size_t>(blockIdx.x) * seq_len;
    const size_t head_offset = head_row_offset * head_dim;

    extern __shared__ float shared[];
    float *shared_k = shared;
    float *shared_v = shared_k + BLOCK_K * head_dim;
    float* shared_q = shared_v + BLOCK_K * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    for (int kv_start = 0; kv_start < seq_len; ) {  // KV-Outer Loop
        const int kv_rows = min(BLOCK_K, seq_len - kv_start);  // actual rows of K/V-Tile
        const int elements = kv_rows * head_dim;

        // Cooperative Loading K/V
        for (int idx = tid; idx < elements; idx += threads) {
            const int local_row = idx / head_dim;  // one head per block
            const int d = idx % head_dim;
            const size_t global_idx = head_offset + static_cast<size_t>(kv_start + local_row) * head_dim + d;

            shared_k[idx] = k[global_idx];
            shared_v[idx] = v[global_idx];
        }
        __syncthreads();
        // Cooperative Loading Q
        for (int q_start = 0; q_start < seq_len; ) {
            const int q_rows = min(BLOCK_Q, seq_len - q_start);
            if (causal && q_start + q_rows <= kv_start) {
                q_start += q_rows;
                continue;
            }

            const size_t q_offset = head_offset + static_cast<size_t>(q_start) * head_dim;
            for (int idx = tid; idx < q_rows * head_dim; idx += threads) {
                const int row = idx / head_dim;
                const int d = idx % head_dim;

                shared_q[q_swizzle(row, d, head_dim)] = q[q_offset + idx];
            }
            __syncthreads();

            // Every lane named in the mask owns the same row and key range.
            if (r < q_rows) {
                const int q_pos = q_start + r;
                const int visible_kv_rows = causal ? max(0, min(kv_rows, q_pos - kv_start + 1)) : kv_rows;

                // QK scores are replicated across the eight lanes after reduction.
                float scores[BLOCK_K];
                for (int c = 0; c < visible_kv_rows; ++c) {
                    float partial_dot = 0.0f;
                    for (int d = lane; d < head_dim; d += GROUP_SIZE) {
                        partial_dot += shared_q[q_swizzle(r, d, head_dim)] * shared_k[c * head_dim + d];
                    }
                    // intra-group reduction
                    for (int offset = GROUP_SIZE / 2; offset > 0; offset >>= 1) {
                        partial_dot += __shfl_xor_sync(shuffle_mask, partial_dot, offset, GROUP_SIZE);
                    }
                    scores[c] = partial_dot * scale;
                }

                if (visible_kv_rows > 0) {
                    // Tile-level softmax
                    float tile_m = scores[0];
                    for (int c = 1; c < visible_kv_rows; ++c) {
                        tile_m = fmaxf(tile_m, scores[c]);
                    }

                    float tile_l = 0.0f;
                    for (int c = 0; c < visible_kv_rows; ++c) {
                        const float weight = expf(scores[c] - tile_m);
                        scores[c] = weight;
                        tile_l += weight;
                    }

                    const size_t row_idx = head_row_offset + q_pos;  // head-row + query-row
                    const size_t out_base = row_idx * head_dim;
                    const bool first_tile = kv_start == 0;

                    float new_m = tile_m;
                    float new_l = tile_l;
                    float old_mass = 0.0f;
                    float tile_scale = 1.0f;

                    if (!first_tile) {
                        const float old_m = row_max[row_idx];
                        const float old_l = row_sum[row_idx];

                        new_m = fmaxf(old_m, tile_m);
                        old_mass = old_l * expf(old_m - new_m);
                        tile_scale = expf(tile_m - new_m);
                        new_l = old_mass + tile_scale * tile_l;
                    }

                    for (int d = lane; d < head_dim; d += GROUP_SIZE) {
                        float tile_pv_d = 0.0f;
                        for (int c = 0; c < visible_kv_rows; ++c) {
                            tile_pv_d += scores[c] * shared_v[c * head_dim + d];
                        }

                        const size_t out_idx = out_base + d;
                        float numerator = tile_scale * tile_pv_d;
                        if (!first_tile) {
                            numerator += old_mass * output[out_idx];
                        }
                        output[out_idx] = numerator / new_l;
                    }

                    // Finish the group's reads of the previous row state before publishing the new state.
                    __syncwarp(shuffle_mask);
                    if (lane == 0) {
                        row_max[row_idx] = new_m;
                        row_sum[row_idx] = new_l;
                    }
                }
            }
            __syncthreads();
            q_start += q_rows;
        }
        kv_start += kv_rows;
    }
}

void launch_flash_attention_v1(
    const float* q, const float* k, const float* v, float* output,
    int batch_size, int head_num, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    if (batch_size <= 0 || head_num <= 0 || seq_len <= 0 || head_dim <= 0 ||
        batch_size > std::numeric_limits<int>::max() / head_num) {
        throw std::invalid_argument("Invalid Flash Attention v1 dimensions or grid");
    }
    const dim3 grid{static_cast<unsigned int>(batch_size * head_num)};
    const dim3 block{THREADS_PER_BLOCK};
    constexpr size_t max_size = std::numeric_limits<size_t>::max();
    if (grid.x > max_size / static_cast<size_t>(seq_len)) {
        throw std::invalid_argument("Flash Attention v1 row count overflows");
    }
    const size_t num_rows = static_cast<size_t>(grid.x) * seq_len;
    if (num_rows > max_size / (2 * sizeof(float)) ||
        num_rows > max_size / sizeof(float) / static_cast<size_t>(head_dim)) {
        throw std::invalid_argument("Flash Attention v1 workspace or tensor size overflows");
    }
    const size_t shared_bytes = static_cast<size_t>(2 * BLOCK_K + BLOCK_Q) * head_dim * sizeof(float);

    void* workspace = nullptr;
    cudaError_t status =
        cudaMallocAsync(&workspace, 2 * num_rows * sizeof(float), stream);
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }

    auto* row_max = static_cast<float*>(workspace);
    float* row_sum = row_max + num_rows;

    flash_attention_v1<BLOCK_Q, BLOCK_K>
        <<<grid, block, shared_bytes, stream>>>(
            q, k, v, output, row_max, row_sum, seq_len, head_dim, causal);

    const cudaError_t launch_status = cudaGetLastError();
    const cudaError_t free_status = cudaFreeAsync(workspace, stream);
    status = launch_status != cudaSuccess ? launch_status : free_status;
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}
