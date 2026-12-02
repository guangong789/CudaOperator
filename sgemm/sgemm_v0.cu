#include <sgemm_global.cuh>

// GLOBAL MEMORY

__global__ void sgemm_gpu(float *a, float *b, float *c) {
    int row = blockDim.y * blockIdx.y + threadIdx.y;
    int col = blockDim.x * blockIdx.x + threadIdx.x;

    if (row < M && col < N) {
        float value = 0.f;
        for (int k = 0; k < K; ++k) {
            value += A(row, k) * B(k, col);  // 第m行 * 第n列
        }
        C(row, col) = value;
    }
}

void launch_sgemm_v0(float *a, float *b, float *c) {
    constexpr unsigned int M_PER_BLOCK{32};
    constexpr unsigned int N_PER_BLOCK{32};

    dim3 block{N_PER_BLOCK, M_PER_BLOCK};
    dim3 grid{(N + N_PER_BLOCK - 1) / N_PER_BLOCK, (M + M_PER_BLOCK - 1) / M_PER_BLOCK};
    sgemm_gpu<<<grid, block>>>(a, b, c);
}
