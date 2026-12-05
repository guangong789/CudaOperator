#include <limits>
#include <stdexcept>

#include <cudaHelper/cuda_check.cuh>
#include <flash_attention_api.cuh>
#include <math_constants.h>

namespace {
    constexpr int WARP_SIZE{32};
    constexpr int GROUP_SIZE{8};
    constexpr int GROUPS_PER_WARP = WARP_SIZE / GROUP_SIZE;
    constexpr int BLOCK_Q = FLASH_ATTENTION_V2_BLOCK_Q;
    constexpr int BLOCK_K{32};
    constexpr int THREADS_PER_BLOCK{128};
    static_assert(BLOCK_Q * GROUP_SIZE == THREADS_PER_BLOCK);
    static_assert(BLOCK_K % GROUP_SIZE == 0);

    __device__ constexpr int q_swizzled_column(int row, int column) {
        return column ^ ((row & (GROUPS_PER_WARP - 1)) * GROUP_SIZE);
    }

    __host__ __device__ constexpr int visible_keys(int kv_rows, int relative_position) {
        if (relative_position < 0) {
            return 0;
        }
        return relative_position < kv_rows ? relative_position + 1 : kv_rows;
    }

    static_assert(visible_keys(16, -1) == 0 && visible_keys(16, 0) == 1 &&
        visible_keys(16, 15) == 16 && visible_keys(16, 16) == 16);

    __device__ __forceinline__ float group_sum(float value, unsigned int shuffle_mask) {
        #pragma unroll
        for (int offset = GROUP_SIZE / 2; offset > 0; offset >>= 1) {
            value += __shfl_xor_sync(shuffle_mask, value, offset, GROUP_SIZE);
        }
        return value;
    }
}

template <int HEAD_DIM>
__global__ void flash_attention_v2(
    const float* q, const float* k, const float* v,
    float* output,
    int seq_len, bool causal
) {
    static_assert(HEAD_DIM % WARP_SIZE == 0);
    constexpr int SCORES_PER_LANE = BLOCK_K / GROUP_SIZE;
    constexpr int ITEMS_PER_LANE = HEAD_DIM / GROUP_SIZE;

    const int tid = static_cast<int>(threadIdx.x);
    const int q_start = static_cast<int>(blockIdx.x * BLOCK_Q);
    const int q_rows = min(BLOCK_Q, seq_len - q_start);
    const size_t head_offset = static_cast<size_t>(blockIdx.y) * seq_len * HEAD_DIM;
    const size_t q_offset = head_offset + static_cast<size_t>(q_start) * HEAD_DIM;

    const int r = tid / GROUP_SIZE;
    const int lane = tid % GROUP_SIZE;
    const int group_base = ((tid % WARP_SIZE) / GROUP_SIZE) * GROUP_SIZE;
    const unsigned int shuffle_mask = 0xffu << group_base;
    const float scale = rsqrtf(static_cast<float>(HEAD_DIM));

    // Persistent online softmax state
    float m = -CUDART_INF_F;
    float l = 0.0f;
    float acc[ITEMS_PER_LANE] = {};

    extern __shared__ float shared[];
    float* shared_k = shared;
    float* shared_v = shared_k + BLOCK_K * HEAD_DIM;
    float* shared_q = shared_v + BLOCK_K * HEAD_DIM;

    // Cooperative Loading Q
    for (int idx = tid; idx < q_rows * HEAD_DIM; idx += THREADS_PER_BLOCK) {
        const int row = idx / HEAD_DIM;
        const int d = idx % HEAD_DIM;

        shared_q[row * HEAD_DIM + q_swizzled_column(row, d)] = q[q_offset + idx];
    }

    const int kv_end = causal ? q_start + q_rows : seq_len;
    for (int kv_start = 0; kv_start < kv_end; ) {
        const int kv_rows = min(BLOCK_K, kv_end - kv_start);
        const size_t kv_offset = head_offset + static_cast<size_t>(kv_start) * HEAD_DIM;

        // Cooperative Loading K/V
        for (int idx = tid; idx < kv_rows * HEAD_DIM; idx += THREADS_PER_BLOCK) {
            shared_k[idx] = k[kv_offset + idx];
            shared_v[idx] = v[kv_offset + idx];
        }
        __syncthreads();  // The first KV barrier also makes the Q tile available.

        const int visible_kv_rows = causal ? visible_keys(kv_rows, q_start + r - kv_start) : kv_rows;
        // Every lane named in the mask owns the same row and key range.
        if (r < q_rows && visible_kv_rows > 0) {
            // QK scores are distributed across the eight lanes.
            float scores[SCORES_PER_LANE] = {};
            #pragma unroll
            for (int slot = 0; slot < SCORES_PER_LANE; ++slot) {
                #pragma unroll 1
                for (int owner = 0; owner < GROUP_SIZE; ++owner) {
                    const int c = slot * GROUP_SIZE + owner;
                    if (c < visible_kv_rows) {
                        float partial_dot = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < ITEMS_PER_LANE; ++i) {
                            const int d = lane + i * GROUP_SIZE;
                            partial_dot += shared_q[r * HEAD_DIM + q_swizzled_column(r, d)]
                                * shared_k[c * HEAD_DIM + d];
                        }
                        const float dot = group_sum(partial_dot, shuffle_mask);
                        if (lane == owner) {
                            scores[slot] = dot * scale;
                        }
                    }
                }
            }

            // Tile-level softmax
            float tile_m = -CUDART_INF_F;
            #pragma unroll
            for (int slot = 0; slot < SCORES_PER_LANE; ++slot) {
                if (slot * GROUP_SIZE + lane < visible_kv_rows) {
                    tile_m = fmaxf(tile_m, scores[slot]);
                }
            }
            #pragma unroll
            for (int offset = GROUP_SIZE / 2; offset > 0; offset >>= 1) {
                tile_m = fmaxf(tile_m, __shfl_xor_sync(shuffle_mask, tile_m, offset, GROUP_SIZE));
            }

            const float new_m = fmaxf(m, tile_m);
            const float alpha = expf(m - new_m);
            float partial_l = 0.0f;
            #pragma unroll
            for (int slot = 0; slot < SCORES_PER_LANE; ++slot) {
                const bool valid = slot * GROUP_SIZE + lane < visible_kv_rows;
                scores[slot] = valid ? expf(scores[slot] - new_m) : 0.0f;
                partial_l += scores[slot];
            }
            l = l * alpha + group_sum(partial_l, shuffle_mask);
            #pragma unroll
            for (int i = 0; i < ITEMS_PER_LANE; ++i) {
                acc[i] *= alpha;
            }

            // Accumulate weighted V into the persistent output.
            #pragma unroll
            for (int slot = 0; slot < SCORES_PER_LANE; ++slot) {
                #pragma unroll 1
                for (int owner = 0; owner < GROUP_SIZE; ++owner) {
                    const int c = slot * GROUP_SIZE + owner;
                    if (c < visible_kv_rows) {
                        const float weight = __shfl_sync(shuffle_mask, scores[slot], owner, GROUP_SIZE);
                        #pragma unroll
                        for (int i = 0; i < ITEMS_PER_LANE; ++i) {
                            const int d = lane + i * GROUP_SIZE;
                            acc[i] += weight * shared_v[c * HEAD_DIM + d];
                        }
                    }
                }
            }
            m = new_m;
        }
        __syncthreads();  // All reads must finish before the next KV tile overwrites shared memory.
        kv_start += kv_rows;
    }

    // Final output normalization
    if (r < q_rows) {
        const float inv_l = 1.0f / l;
        const size_t out_base = q_offset + r * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < ITEMS_PER_LANE; ++i) {
            output[out_base + lane + i * GROUP_SIZE] = acc[i] * inv_l;
        }
    }
}

void launch_flash_attention_v2(
    const float* q, const float* k, const float* v, float* output,
    int batch_size, int head_num, int seq_len, int head_dim,
    bool causal, cudaStream_t stream
) {
    if (batch_size <= 0 || head_num <= 0 || seq_len <= 0 || head_dim <= 0 ||
        batch_size > std::numeric_limits<int>::max() / head_num) {
        throw std::invalid_argument("Invalid Flash Attention v2 dimensions or batch/head count");
    }
    constexpr int D = FLASH_ATTENTION_V2_HEAD_DIM;
    if (head_dim != D) {
        launch_flash_attention_v1(q, k, v, output, batch_size, head_num, seq_len, head_dim, causal, stream);
        return;
    }

    const int heads = batch_size * head_num;
    const int q_tiles = (seq_len - 1) / BLOCK_Q + 1;
    if (static_cast<size_t>(heads) > std::numeric_limits<size_t>::max() / sizeof(float) / D / seq_len) {
        throw std::invalid_argument("Flash Attention v2 tensor size overflows size_t");
    }
    int device, grid_x_limit, grid_y_limit;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&grid_x_limit, cudaDevAttrMaxGridDimX, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&grid_y_limit, cudaDevAttrMaxGridDimY, device));
    if (q_tiles > grid_x_limit || heads > grid_y_limit) {
        throw std::invalid_argument("Flash Attention v2 grid exceeds device limits");
    }

    const dim3 grid{static_cast<unsigned int>(q_tiles), static_cast<unsigned int>(heads)};
    constexpr size_t shared_bytes = (2 * BLOCK_K + BLOCK_Q) * D * sizeof(float);

    flash_attention_v2<D>
        <<<grid, THREADS_PER_BLOCK, shared_bytes, stream>>>(
            q, k, v, output, seq_len, causal);
    CUDA_CHECK(cudaGetLastError());
}
