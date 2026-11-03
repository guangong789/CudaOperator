#include <softmax_global.cuh>

// float4 vectorized

template<int NUM_PER_THREAD>
__global__ void softmax_v2(float* input, float* output) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int col = tid * NUM_PER_THREAD;
    const int idx = row * N + col;

    __shared__ float smem[N / NUM_PER_THREAD];
    float4 vals = FETCH_FLOAT4(input[idx]);
    float local_max = fmaxf(fmaxf(vals.x, vals.y), fmaxf(vals.z, vals.w));
    smem[tid] = local_max;
    __syncthreads();
    // block reduce max
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
        if (tid < stride) {
            smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        }
        __syncthreads();
    }
    if (tid < 32) {
        float vmax = warpReduceMax(smem[tid]);
        if (tid == 0) smem[0] = vmax;
    }
    __syncthreads();
    const float max_val = smem[0];
    // All warps must consume the maximum before smem is reused for sums.
    __syncthreads();
    // exp
    float4 exps = {expf(vals.x - max_val), expf(vals.y - max_val), expf(vals.z - max_val), expf(vals.w - max_val)};
    float local_sum = exps.x + exps.y + exps.z + exps.w;
    smem[tid] = local_sum;
    __syncthreads();
    // block reduce sum
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid < 32) {
        float vsum = warpReduceSum(smem[tid]);
        if (tid == 0) smem[0] = vsum;
    }
    __syncthreads();
    const float sum = smem[0];
    // normalize
    float4 out = {exps.x / sum, exps.y / sum, exps.z / sum, exps.w / sum};
    FETCH_FLOAT4(output[idx]) = out;
}

void launch_softmax_v2(float* input, float* output) {
    constexpr int NUM_PER_THREAD = 4;
    dim3 block{N / NUM_PER_THREAD};
    dim3 grid{M};

    softmax_v2<NUM_PER_THREAD><<<grid, block>>>(input, output);
}

#ifdef SOFTMAX_STANDALONE

#include <cmath>
#include <cstdlib>

int main() {
    const auto check_cuda = [](cudaError_t status, const char* operation) {
        if (status != cudaSuccess) {
            fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
            exit(EXIT_FAILURE);
        }
    };
    constexpr size_t m_size = M * N * sizeof(float);
    float *mH_input = (float *)calloc(M * N, sizeof(float));
    float *mH_output = (float *)calloc(M * N, sizeof(float));
    float *mH_ref = (float *)calloc(M * N, sizeof(float));
    if (!mH_input || !mH_output || !mH_ref) {
        fprintf(stderr, "Host allocation failed\n");
        free(mH_input);
        free(mH_output);
        free(mH_ref);
        return EXIT_FAILURE;
    }

    float *mD_input, *mD_output;
    check_cuda(cudaMalloc((void **)&mD_input, m_size), "cudaMalloc(input)");
    check_cuda(cudaMalloc((void **)&mD_output, m_size), "cudaMalloc(output)");

    const char* cases[] = {"seeded random [-1,1]", "constant 2", "mixed logits [-1000,1000]"};
    bool all_pass = true;
    for (int test = 0; test < 3; ++test) {
        if (test == 0) {
            srand48(2026);
            random_m(M, N, mH_input);
        } else if (test == 1) {
            std::fill_n(mH_input, M * N, 2.0f);
        } else {
            for (int row = 0; row < M; ++row) {
                for (int col = 0; col < N; ++col) {
                    mH_input[row * N + col] = -1000.0f
                        + 2000.0f * ((37 * col + 17 * row) % N) / (N - 1);
                }
            }
        }
        printf("===== %s (M=%d, N=%d) =====\n", cases[test], M, N);
        softmax_cpu(mH_input, mH_ref);
        check_cuda(cudaMemcpy(mD_input, mH_input, m_size, cudaMemcpyHostToDevice), "cudaMemcpy(H2D)");
        // Poison output with NaNs so unwritten elements cannot silently pass.
        check_cuda(cudaMemset(mD_output, 0xff, m_size), "cudaMemset(output)");
        launch_softmax_v2(mD_input, mD_output);
        check_cuda(cudaGetLastError(), "softmax_v2 launch");
        check_cuda(cudaDeviceSynchronize(), "softmax_v2 execution");
        check_cuda(cudaMemcpy(mH_output, mD_output, m_size, cudaMemcpyDeviceToHost), "cudaMemcpy(D2H)");

        bool finite = true;
        for (int i = 0; i < M * N; ++i) {
            if (!std::isfinite(mH_output[i]) || !std::isfinite(mH_ref[i])) {
                fprintf(stderr, "Non-finite value at %d: gpu=%e ref=%e\n", i, mH_output[i], mH_ref[i]);
                finite = false;
                break;
            }
        }
        const bool pass = finite && softmax_cmp(mH_output, mH_ref);
        printf("CASE RESULT: %s\n", pass ? "PASS" : "FAIL");
        all_pass = all_pass && pass;
    }

    check_cuda(cudaFree(mD_input), "cudaFree(input)");
    check_cuda(cudaFree(mD_output), "cudaFree(output)");
    free(mH_input);
    free(mH_output);
    free(mH_ref);

    return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}

#endif
