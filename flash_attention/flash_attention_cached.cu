#include <flash_attention_cached_api.cuh>
#include <cudaHelper/cuda_check.cuh>
#include <cstddef>
#include <limits>
#include <math_constants.h>

namespace {
    constexpr int HEAD_DIM = 64;
    constexpr int BLOCK_Q = 16;
    constexpr int BLOCK_K = 32;
    constexpr int THREADS_PER_BLOCK = 128;
    constexpr size_t SHARED_BYTES = (BLOCK_Q + 2 * BLOCK_K) * HEAD_DIM * sizeof(float);
    constexpr int WARP_SIZE = 32;
    constexpr int GROUP_SIZE = 8;
    constexpr int GROUPS_PER_WARP = WARP_SIZE / GROUP_SIZE;
    constexpr int SCORES_PER_LANE = BLOCK_K / GROUP_SIZE;
    constexpr int ITEMS_PER_LANE = HEAD_DIM / GROUP_SIZE;

    static_assert(BLOCK_Q * GROUP_SIZE == THREADS_PER_BLOCK);
    static_assert(BLOCK_K % GROUP_SIZE == 0);
    static_assert(HEAD_DIM % GROUP_SIZE == 0);
    static_assert(WARP_SIZE % GROUP_SIZE == 0);

    __device__ constexpr int q_swizzled_column(int row, int column) {
        return column ^ (
            (row & (GROUPS_PER_WARP - 1)) * GROUP_SIZE
        );
    }

    __host__ __device__ constexpr int visible_keys(int kv_rows, int relative_position) {
        if (relative_position < 0) {
            return 0;
        }
        return relative_position < kv_rows ? relative_position + 1 : kv_rows;
    }

    __device__ __forceinline__ float group_sum(float value, unsigned int shuffle_mask) {
        #pragma unroll
        for (int offset = GROUP_SIZE / 2; offset > 0; offset >>= 1) {
            value += __shfl_xor_sync(
                shuffle_mask,
                value,
                offset,
                GROUP_SIZE
            );
        }

        return value;
    }

    __global__ void flash_attention_cached(
        const float* q, const float* k_cache, const float* v_cache, float* output,
        int q_len, int kv_len, int capacity
    ) {
        const int tid = static_cast<int>(threadIdx.x);

        const int r = tid / GROUP_SIZE;
        const int lane = tid % GROUP_SIZE;

        const int group_base = ((tid % WARP_SIZE) / GROUP_SIZE) * GROUP_SIZE;  // group start index of warp
        // (tid % WARP_SIZE): thread_id of warp
        // ((tid % WARP_SIZE) / GROUP_SIZE): group_id of warp
        const unsigned int shuffle_mask = 0xffu << group_base;

        const int q_start = static_cast<int>(blockIdx.x * BLOCK_Q);
        const int q_rows = min(BLOCK_Q, q_len - q_start);

        // Full layer views: capacity strides K/V heads, q_len strides Q/O heads.
        const size_t qo_head_offset = static_cast<size_t>(blockIdx.y) * q_len * HEAD_DIM;
        const size_t kv_head_offset = static_cast<size_t>(blockIdx.y) * capacity * HEAD_DIM;
        const size_t q_offset = qo_head_offset + static_cast<size_t>(q_start) * HEAD_DIM;
        const int position_offset = kv_len - q_len;

        extern __shared__ float shared[];
        float* shared_k = shared;
        float* shared_v = shared_k + BLOCK_K * HEAD_DIM;
        float* shared_q = shared_v + BLOCK_K * HEAD_DIM;

        const float scale = rsqrtf(static_cast<float>(HEAD_DIM));
        float m = -CUDART_INF_F;
        float l = 0.0f;
        float acc[ITEMS_PER_LANE] = {};

        for (int idx = tid; idx < q_rows * HEAD_DIM; idx += THREADS_PER_BLOCK) {
            const int row = idx / HEAD_DIM;
            const int d = idx % HEAD_DIM;

            shared_q[row * HEAD_DIM + q_swizzled_column(row, d)] = q[q_offset + idx];
        }

        // Global exclusive key bound for the last valid query in this CTA.
        const int kv_end = position_offset + q_start + q_rows;
        for (int kv_start = 0; kv_start < kv_end; ) {
            const int kv_rows = min(BLOCK_K, kv_end - kv_start);
            const size_t kv_offset = kv_head_offset + static_cast<size_t>(kv_start) * HEAD_DIM;

            for (int idx = tid; idx < kv_rows * HEAD_DIM; idx += THREADS_PER_BLOCK) {
                shared_k[idx] = k_cache[kv_offset + idx];
                shared_v[idx] = v_cache[kv_offset + idx];
            }
            __syncthreads();

            if (r < q_rows) {
                const int global_q_row = position_offset + q_start + r;
                const int visible_kv_rows = visible_keys(kv_rows, global_q_row - kv_start);

                if (visible_kv_rows > 0) {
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
            }

            // Even inactive query groups must finish before the next cooperative load.
            __syncthreads();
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
}

void launch_flash_attention_cached(
    const float* q, const float* k_cache, const float* v_cache, float* output,
    int num_heads, int q_len, int kv_len, int capacity, cudaStream_t stream
) {
    if (!q || !k_cache || !v_cache || !output) {
        throw std::invalid_argument("Null cached attention pointer");
    }
    if (output == q || output == k_cache || output == v_cache) {
        throw std::invalid_argument("Output must be separate from inputs");
    }
    if (num_heads <= 0 || q_len <= 0 || q_len > kv_len || kv_len > capacity ||
        (q_len != kv_len && q_len != 1)) {
        throw std::invalid_argument("Invalid cached attention dimensions");
    }
    // Capacity bounds both tensor sizes. Widen before multiplying in the kernel too.
    if (static_cast<size_t>(num_heads) >
        std::numeric_limits<size_t>::max() / sizeof(float) / HEAD_DIM / capacity) {
        throw std::invalid_argument("Cached attention tensor size overflows size_t");
    }

    const int q_tiles = (q_len - 1) / BLOCK_Q + 1;
    int device, max_x, max_y;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_x, cudaDevAttrMaxGridDimX, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_y, cudaDevAttrMaxGridDimY, device));
    if (q_tiles > max_x || num_heads > max_y) {
        throw std::invalid_argument("Cached attention grid exceeds device limits");
    }

    const dim3 grid(static_cast<unsigned>(q_tiles), static_cast<unsigned>(num_heads));
    flash_attention_cached<<<grid, THREADS_PER_BLOCK, SHARED_BYTES, stream>>>(
        q, k_cache, v_cache, output, q_len, kv_len, capacity);
    CUDA_CHECK(cudaGetLastError());
}
