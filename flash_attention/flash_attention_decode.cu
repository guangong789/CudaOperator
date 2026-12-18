#include <flash_attention_decode_api.cuh>
#include <cudaHelper/cuda_check.cuh>
#include <limits>
#include <math_constants.h>
#include <stdexcept>

namespace {
    constexpr int D = 64, WARP = 32;
    constexpr float SCALE = 0.125f;

    // Tile=1 streams a single token. Tile=4 shares one online update across four scores.
    template<int Tile>
    __global__ void decode(const float* q, const float* k, const float* v,
                           float* out, int kv_len, int capacity) {
        const size_t head = blockIdx.x;
        const size_t row = head * D + threadIdx.x;
        const size_t base = head * capacity * D + threadIdx.x;
        const float q0 = q[row], q1 = q[row + WARP];
        float m = -CUDART_INF_F, l = 0, acc0 = 0, acc1 = 0;

        #pragma unroll 1
        for (size_t j = 0; j < size_t(kv_len); j += Tile) {
            float k0[Tile], k1[Tile], v0[Tile], v1[Tile], score[Tile];
            #pragma unroll
            for (int i = 0; i < Tile; ++i) {
                const size_t p = base + (j + i) * D;
                // Uniform across the warp. Slot zero is always valid.
                if (i == 0 || j + i < size_t(kv_len)) {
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
                score[i] = (i == 0 || j + i < size_t(kv_len)) ? score[i] * SCALE : -CUDART_INF_F;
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
        out[row] = acc0 / l;
        out[row + WARP] = acc1 / l;
    }

    template<int Tile>
    void launch(const float* q, const float* k, const float* v, float* out,
                int heads, int length, int capacity, cudaStream_t stream) {
        if (!q || !k || !v || !out || out == q || out == k || out == v)
            throw std::invalid_argument("Invalid decode pointers");
        if (heads <= 0 || length <= 0 || length > capacity ||
            size_t(heads) > std::numeric_limits<size_t>::max() / sizeof(float) / D / capacity)
            throw std::invalid_argument("Invalid decode dimensions");
        // Positive int heads fit grid.x on SM 3.0 and later.
        decode<Tile><<<heads, WARP, 0, stream>>>(q, k, v, out, length, capacity);
        CUDA_CHECK(cudaGetLastError());
    }
}

void launch_flash_attention_decode_v1(
    const float* q, const float* k, const float* v, float* out,
    int heads, int length, int capacity, cudaStream_t stream) {
    launch<1>(q, k, v, out, heads, length, capacity, stream);
}

void launch_flash_attention_decode_v2(
    const float* q, const float* k, const float* v, float* out,
    int heads, int length, int capacity, cudaStream_t stream) {
    launch<4>(q, k, v, out, heads, length, capacity, stream);
}
