#include <sgemm_global.cuh>

// SHARED MEMORY

template <unsigned int M_PER_BLOCK, unsigned int N_PER_BLOCK, unsigned int K_PER_BLOCK>
__global__ void sgemm_gpu(float *a, float *b, float *c) {
    constexpr unsigned int TILE_CNT = (K + K_PER_BLOCK - 1) / K_PER_BLOCK;
    int ty = threadIdx.y, tx = threadIdx.x;
    int row = blockIdx.y * M_PER_BLOCK + ty;
    int col = blockIdx.x * N_PER_BLOCK + tx;

    __shared__ float shared_a[M_PER_BLOCK][K_PER_BLOCK];
    __shared__ float shared_b[K_PER_BLOCK][N_PER_BLOCK];

    float value = 0.0f;

    #pragma unroll
    for (int t = 0; t < TILE_CNT; ++t) {  // 每一轮 K_PER_BLOCK 长度
        int col_a = t * K_PER_BLOCK + tx;
        shared_a[ty][tx] = (row < M && col_a < K) ? A(row, col_a) : 0.0f;
        int row_b = t * K_PER_BLOCK + ty;
        shared_b[ty][tx] = (row_b < K && col < N) ? B(row_b, col) : 0.0f;
        __syncthreads();

        for (int k = 0; k < K_PER_BLOCK; ++k) {
            value += shared_a[ty][k] * shared_b[k][tx];
        }
        __syncthreads();
    }
    if (row < M && col < N) {
        C(row, col) = value;
    }
}

void launch_sgemm_v1(float *a, float *b, float *c) {
    constexpr unsigned int M_PER_BLOCK{32};
    constexpr unsigned int N_PER_BLOCK{32};
    constexpr unsigned int K_PER_BLOCK{32};

    dim3 block{N_PER_BLOCK, M_PER_BLOCK};
    dim3 grid{(N + N_PER_BLOCK - 1) / N_PER_BLOCK, (M + M_PER_BLOCK - 1) / M_PER_BLOCK};
    sgemm_gpu<M_PER_BLOCK, N_PER_BLOCK, K_PER_BLOCK><<<grid, block>>>(a, b, c);
}
