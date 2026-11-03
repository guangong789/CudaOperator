#include <softmax_global.cuh>

// shuffle

__global__ void softmax_v1(float *input, float *output) {
    int row = blockIdx.x, col = threadIdx.x;
    int index = row * N + col; 

    __shared__ float shared_m[N];
    float val = input[index];
    shared_m[col] = val;
    __syncthreads();
    
    // reduce max
    for (int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
        if (col < stride) {
            shared_m[col] = fmaxf(shared_m[col], shared_m[col + stride]);
        }
        __syncthreads();
    }
    if (col < 32) {
        float vmax = warpReduceMax(shared_m[col]);
        if (col == 0) shared_m[0] = vmax;
    }
    __syncthreads();
    float max_val = shared_m[0];
    // All warps must consume the maximum before smem is reused for sums.
    __syncthreads();
    // exp
    float exp_val = expf(val - max_val);
    shared_m[col] = exp_val;
    __syncthreads();
    // reduce sum
    for(int stride = blockDim.x / 2; stride >= 32; stride >>= 1) {
        if(col < stride) shared_m[col] += shared_m[col + stride];
        __syncthreads();
    }
    if (col < 32) {
        float vsum = warpReduceSum(shared_m[col]);
        if (col == 0) shared_m[0] = vsum;
    }
    __syncthreads();
    float sum = shared_m[0];
    // normalize
    output[index] = exp_val / sum;
}

void launch_softmax_v1(float* input, float* output) {
    dim3 block{N};
    dim3 grid{M};

    softmax_v1<<<grid, block>>>(input, output);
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
        launch_softmax_v1(mD_input, mD_output);
        check_cuda(cudaGetLastError(), "softmax_v1 launch");
        check_cuda(cudaDeviceSynchronize(), "softmax_v1 execution");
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
