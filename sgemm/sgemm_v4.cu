#include <sgemm_global.cuh>

// OUTER PRODUCT: TRANSPOSE

template<unsigned int M_PER_BLOCK, unsigned int N_PER_BLOCK, unsigned int K_PER_BLOCK, 
    unsigned int M_PER_THREAD, unsigned int N_PER_THREAD>
__global__ void sgemm_gpu(float *a, float *b, float *c) {
    constexpr unsigned int TILE_CNT = (K + K_PER_BLOCK - 1) / K_PER_BLOCK;
    int tx = threadIdx.x, ty = threadIdx.y;  // [0, 15]
    int block_row = blockIdx.y * M_PER_BLOCK;
    int block_col = blockIdx.x * N_PER_BLOCK;
    // 每线程负责的起始点
    int thread_row = ty * M_PER_THREAD;
    int thread_col = tx * N_PER_THREAD;
    int tid = ty * blockDim.x + tx;

    __shared__ float shared_a[K_PER_BLOCK][M_PER_BLOCK];  // transpose to {16, 64}
    __shared__ float shared_b[K_PER_BLOCK][N_PER_BLOCK];  // {16, 64}
    float reg_a[M_PER_THREAD] = {0.0f};
    float reg_b[N_PER_THREAD] = {0.0f};
    float tmp[M_PER_THREAD][N_PER_THREAD] = {0.0f};  // 4*4

    #pragma unroll
    for (int t = 0; t < TILE_CNT; ++t) {  // 分块加载 
        // shared_a: transpose
        {
            int s_row = tid / (K_PER_BLOCK / 4); 
            int s_col = (tid % (K_PER_BLOCK / 4)) * 4;
            int g_row = block_row + s_row;
            int g_col = t * K_PER_BLOCK + s_col;

            float trans_load[4];
            bool full_a = g_row < M && g_col + 3 < K;
            if (full_a) {
                FETCH_FLOAT4(trans_load[0]) = FETCH_FLOAT4(A(g_row, g_col));
                shared_a[s_col + 0][s_row] = trans_load[0];
                shared_a[s_col + 1][s_row] = trans_load[1];
                shared_a[s_col + 2][s_row] = trans_load[2];
                shared_a[s_col + 3][s_row] = trans_load[3];
            } else {
                for (int j = 0; j < 4; ++j) {
                    shared_a[s_col + j][s_row] = (g_row < M && g_col + j < K) ? A(g_row, g_col + j) : 0.0f;
                }
            }
        }
        // shared_b
        {
            int s_row = tid / (N_PER_BLOCK / 4);
            int s_col = (tid % (N_PER_BLOCK / 4)) * 4;
            int g_row = t * K_PER_BLOCK + s_row;
            int g_col = block_col + s_col;

            bool full_b = g_row < K && g_col + 3 < N;
            if (full_b) {
                FETCH_FLOAT4(shared_b[s_row][s_col]) = FETCH_FLOAT4(B(g_row, g_col));
            } else {
                for (int j = 0; j < 4; ++j) {
                    shared_b[s_row][s_col + j] = (g_row < K && g_col + j < N) ? B(g_row, g_col + j) : 0.0f;
                }
            }
        }
        __syncthreads();
        // outer product  
        int valid_k = (t == TILE_CNT - 1) ? (K - t * K_PER_BLOCK) : K_PER_BLOCK;
        #pragma unroll
        for (int k = 0; k < valid_k; ++k) {
            FETCH_FLOAT4(reg_a[0]) = FETCH_FLOAT4(shared_a[k][thread_row]);
            FETCH_FLOAT4(reg_b[0]) = FETCH_FLOAT4(shared_b[k][thread_col]);
            for (int i = 0; i < M_PER_THREAD; ++i) {
                for (int j = 0; j < N_PER_THREAD; ++j) {
                    tmp[i][j] += reg_a[i] * reg_b[j];
                }
            }
        }
        __syncthreads();
    }

    for (int i = 0; i < M_PER_THREAD; ++i) {
        int global_row = block_row + thread_row + i;
        int global_col = block_col + thread_col;
        if (global_row < M && global_col + 3 < N) {
            FETCH_FLOAT4(C(global_row, global_col)) = FETCH_FLOAT4(tmp[i][0]);
        } else if (global_row < M) {
            for (int j = 0; global_col + j < N; ++j) {
                C(global_row, global_col + j) = tmp[i][j];
            }
        }
    }
}

void launch_sgemm_v4(float *a, float *b, float *c) {
    constexpr unsigned int M_PER_BLOCK{64};
    constexpr unsigned int N_PER_BLOCK{64};
    constexpr unsigned int K_PER_BLOCK{16};
    constexpr unsigned int M_PER_THREAD{4};
    constexpr unsigned int N_PER_THREAD{4};

    constexpr unsigned int M_THREAD_PER_BLOCK = M_PER_BLOCK / M_PER_THREAD;
    constexpr unsigned int N_THREAD_PER_BLOCK = N_PER_BLOCK / N_PER_THREAD;  // 16

    dim3 block{N_THREAD_PER_BLOCK, M_THREAD_PER_BLOCK};  // float4 加载，每线程加载 1 float4, 计算 4*4
    dim3 grid{(N + N_PER_BLOCK - 1) / N_PER_BLOCK, (M + M_PER_BLOCK - 1) / M_PER_BLOCK};
    sgemm_gpu<M_PER_BLOCK, N_PER_BLOCK, K_PER_BLOCK, M_PER_THREAD, N_PER_THREAD><<<grid, block>>>(a, b, c);
}
