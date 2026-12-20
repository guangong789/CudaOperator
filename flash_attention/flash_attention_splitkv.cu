#include <flash_attention_splitkv_api.cuh>
#include <flash_attention_decode_api.cuh>
#include <cudaHelper/cuda_check.cuh>
#include <math_constants.h>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
    constexpr int D = 64, WARP = 32, Tile = 4;
    constexpr float SCALE = 0.125f;
    constexpr unsigned MASK = 0xffffffffu;

    __global__ void partial_attention(const float* q, const float* k, const float* v,
                                      float* workspace, int length, int capacity) {
        const size_t head = blockIdx.y, split = blockIdx.x, splits = gridDim.x;
        const size_t part = head * splits + split;
        const size_t begin = split * length / splits;
        const size_t end = (split + 1) * length / splits;
        const size_t row = head * D + threadIdx.x;
        const size_t base = head * capacity * D + threadIdx.x;
        const float q0 = q[row], q1 = q[row + WARP];
        float m = -CUDART_INF_F, l = 0, acc0 = 0, acc1 = 0;

        // Keep the C1-V2 register tile. Empty partitions bypass all KV loads
        // and write the initial state, including all 64 zero accumulators.
        #pragma unroll 1
        for (size_t j = begin; j < end; j += Tile) {
            float k0[Tile], k1[Tile], v0[Tile], v1[Tile], score[Tile];
            #pragma unroll
            for (int i = 0; i < Tile; ++i) {
                const size_t p = base + (j + i) * D;
                // Uniform across the warp. Slot zero is always valid.
                if (i == 0 || j + i < end) {
                    k0[i] = k[p];
                    k1[i] = k[p + WARP];
                    v0[i] = v[p];
                    v1[i] = v[p + WARP];
                } else {
                    k0[i] = k1[i] = v0[i] = v1[i] = 0;
                }
            }
            #pragma unroll
            for (int i = 0; i < Tile; ++i)
                score[i] = q0 * k0[i] + q1 * k1[i];

            #pragma unroll
            for (int delta = 16; delta; delta >>= 1) {
                #pragma unroll
                for (int i = 0; i < Tile; ++i)
                    score[i] += __shfl_xor_sync(0xffffffffu, score[i], delta);
            }

            float next = m;
            #pragma unroll
            for (int i = 0; i < Tile; ++i) {
                score[i] = (i == 0 || j + i < end) ? score[i] * SCALE : -CUDART_INF_F;
                next = fmaxf(next, score[i]);
            }
            const float alpha = expf(m - next);
            float sum = 0, pv0 = 0, pv1 = 0;
            #pragma unroll
            for (int i = 0; i < Tile; ++i) {
                const float weight = expf(score[i] - next);
                sum += weight;
                pv0 += weight * v0[i];
                pv1 += weight * v1[i];
            }
            l = alpha * l + sum;
            acc0 = alpha * acc0 + pv0;
            acc1 = alpha * acc1 + pv1;
            m = next;
        }
        const size_t dst = part * D + threadIdx.x;
        workspace[dst] = acc0;
        workspace[dst + WARP] = acc1;
        if (threadIdx.x == 0) {
            float* stats = workspace + size_t(gridDim.y) * splits * D;
            stats[2 * part] = m;
            stats[2 * part + 1] = l;
        }
    }

    __global__ void merge_attention(const float* workspace, float* output, int splits) {
        const int lane = threadIdx.x;
        const size_t head = blockIdx.x;
        const float* stats = workspace + size_t(gridDim.x) * splits * D;
        const size_t part = head * splits + lane;
        const float m = lane < splits ? stats[2 * part] : -CUDART_INF_F;
        const float l = lane < splits ? stats[2 * part + 1] : 0.f;
        float peak = m;
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(MASK, peak, delta));

        // Every valid head contains at least one nonempty partition.
        const float weight = l > 0.f ? expf(m - peak) : 0.f;
        float sum = weight * l;
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1)
            sum += __shfl_xor_sync(MASK, sum, delta);

        // Lanes now own output dimensions, broadcasting one scalar per partition.
        float a = 0, b = 0;
        for (int i = 0; i < splits; ++i) {
            const float w = __shfl_sync(MASK, weight, i);
            const size_t p = (head * splits + i) * D + lane;
            a += w * workspace[p];
            b += w * workspace[p + WARP];
        }
        output[head * D + lane] = a / sum;
        output[head * D + lane + WARP] = b / sum;
    }

    size_t bytes_for(size_t count, size_t stride) {
        if (count > std::numeric_limits<size_t>::max() / sizeof(float) / stride)
            throw std::invalid_argument("Split-KV size overflow");
        return count * stride * sizeof(float);
    }

    // Compare address ranges without dereferencing device pointers.
    struct Range {
        uintptr_t first, last;
        Range(const float* ptr, size_t bytes) : first(reinterpret_cast<uintptr_t>(ptr)) {
            if (!ptr || first % alignof(float) || bytes > UINTPTR_MAX - first)
                throw std::invalid_argument("Invalid Split-KV pointer range");
            last = first + bytes;
        }
        void disjoint(Range other) const {
            if (first < other.last && other.first < last)
                throw std::invalid_argument("Overlapping Split-KV buffers");
        }
    };

    Range workspace_range(const float* workspace, size_t bytes, int heads, int splits) {
        const size_t required = flash_attention_splitkv_workspace_bytes(heads, splits);
        if (!required || bytes < required)
            throw std::invalid_argument("Expected S >= 2 and sufficient Split-KV workspace");
        return Range(workspace, required);
    }

    void validate_inputs(const float* q, const float* k, const float* v,
                         int heads, int length, int capacity, Range destination) {
        if (length <= 0 || length > capacity)
            throw std::invalid_argument("Invalid Split-KV length");
        const size_t cache_bytes = bytes_for(heads, size_t(capacity) * D);
        destination.disjoint(Range(q, bytes_for(heads, D)));
        destination.disjoint(Range(k, cache_bytes));
        destination.disjoint(Range(v, cache_bytes));
    }

    void enqueue_merge(const float* workspace, float* output, int heads, int splits,
                       cudaStream_t stream) {
        merge_attention<<<heads, WARP, 0, stream>>>(workspace, output, splits);
        CUDA_CHECK(cudaGetLastError());
    }
}

size_t flash_attention_splitkv_workspace_bytes(int heads, int splits) {
    // Positive int fits grid.x; the partial kernel uses grid.y for heads.
    if (heads <= 0 || splits < 1 || splits > WARP || (splits > 1 && heads > 65535))
        throw std::invalid_argument("Invalid Split-KV grid");
    return splits == 1 ? 0 : bytes_for(heads, splits * (D + 2));
}

void splitkv::launch_partial(const float* q, const float* k, const float* v,
                             float* workspace, size_t bytes, int heads, int length,
                             int capacity, int splits, cudaStream_t stream) {
    const auto dst = workspace_range(workspace, bytes, heads, splits);
    validate_inputs(q, k, v, heads, length, capacity, dst);
    partial_attention<<<dim3(splits, heads), WARP, 0, stream>>>(
        q, k, v, workspace, length, capacity);
    CUDA_CHECK(cudaGetLastError());
}

void splitkv::launch_merge(const float* workspace, size_t bytes, float* output,
                           int heads, int splits, cudaStream_t stream) {
    const auto src = workspace_range(workspace, bytes, heads, splits);
    src.disjoint(Range(output, bytes_for(heads, D)));
    enqueue_merge(workspace, output, heads, splits, stream);
}

void launch_flash_attention_splitkv(
    const float* q, const float* k, const float* v, float* output,
    float* workspace, size_t bytes, int heads, int length, int capacity,
    int splits, cudaStream_t stream) {
    const size_t required = flash_attention_splitkv_workspace_bytes(heads, splits);
    const Range dst(output, bytes_for(heads, D));
    validate_inputs(q, k, v, heads, length, capacity, dst);
    if (!required) {
        launch_flash_attention_decode_v2(q, k, v, output, heads, length, capacity, stream);
        return;
    }
    dst.disjoint(workspace_range(workspace, bytes, heads, splits));
    splitkv::launch_partial(q, k, v, workspace, bytes, heads, length, capacity, splits, stream);
    enqueue_merge(workspace, output, heads, splits, stream);
}
