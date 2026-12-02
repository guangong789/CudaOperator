#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <unistd.h>

#include <cudaHelper/benchmark.cuh>
#include <sgemm_reference.cuh>

#ifndef SGEMM_BENCHMARK_BUILD_CONFIG
#define SGEMM_BENCHMARK_BUILD_CONFIG ""
#endif

namespace {
    constexpr int WARMUP = 20;
    constexpr int ITER = 200;
    constexpr int BATCHES = 5;
    constexpr long SEED = 2026;
    using Samples = std::array<double, BATCHES>;

    void check_cublas(cublasStatus_t status, const char* expression, int line) {
        if (status != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error(std::string("cuBLAS error ") + cublasGetStatusString(status)
                + " from " + expression + " at " + __FILE__ + ":" + std::to_string(line));
        }
    }
    #define CUBLAS_CHECK(call) check_cublas((call), #call, __LINE__)

    void validate(const std::vector<float>& output, const std::vector<float>& reference) {
        for (int row = 0; row < M; ++row) {
            for (int col = 0; col < N; ++col) {
                const size_t index = static_cast<size_t>(row) * N_PAD + col;
                if (!std::isfinite(output[index]) || !std::isfinite(reference[index])) {
                    throw std::runtime_error("Non-finite logical C at (" + std::to_string(row)
                        + "," + std::to_string(col) + ")");
                }
            }
        }
        if (!sgemm_cmp(reference.data(), output.data())) {
            throw std::runtime_error("SGEMM v5/cuBLAS correctness preflight failed");
        }
    }
}

int main() {
    constexpr size_t countA = static_cast<size_t>(M) * K_PAD;
    constexpr size_t countB = static_cast<size_t>(K) * N_PAD;
    constexpr size_t countC = static_cast<size_t>(M) * N_PAD;
    float *dA = nullptr, *dB = nullptr, *dC = nullptr, *dRef = nullptr;
    cublasHandle_t handle = nullptr;
    Samples v5_samples{}, cublas_samples{};
    cuda_helper::TimingStatistics v5_stats{}, cublas_stats{};
    int result = EXIT_SUCCESS;

    try {
        std::vector<float> hA(countA, 0.f), hB(countB, 0.f);
        std::vector<float> output(countC), reference(countC);
        srand48(SEED);
        for (int row = 0; row < M; ++row) {
            for (int col = 0; col < K; ++col) {
                hA[static_cast<size_t>(row) * K_PAD + col] = 2.f * static_cast<float>(drand48()) - 1.f;
            }
        }
        for (int row = 0; row < K; ++row) {
            for (int col = 0; col < N; ++col) {
                hB[static_cast<size_t>(row) * N_PAD + col] = 2.f * static_cast<float>(drand48()) - 1.f;
            }
        }
        CUDA_CHECK(cudaMalloc(&dA, countA * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dB, countB * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dC, countC * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dRef, countC * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), countA * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), countB * sizeof(float), cudaMemcpyHostToDevice));

        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
        CUBLAS_CHECK(cublasSetStream(handle, nullptr));
        CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
        cublasMath_t math_mode;
        CUBLAS_CHECK(cublasGetMathMode(handle, &math_mode));
        if (math_mode != CUBLAS_PEDANTIC_MATH) {
            throw std::runtime_error("cuBLAS pedantic math mode was not retained");
        }
        int cublas_version = 0;
        CUBLAS_CHECK(cublasGetVersion(handle, &cublas_version));
        cuda_helper::print_benchmark_header("SGEMM", SGEMM_BENCHMARK_BUILD_CONFIG);
        printf("Input: M=%d K=%d N=%d lda=%d ldb=%d ldc=%d FP32 row-major seed=%ld\n",
            M, K, N, K_PAD, N_PAD, N_PAD, SEED);
        printf("Baseline: cuBLAS (version=%d, pedantic FP32, alpha=1 beta=0)\n", cublas_version);
        cuda_helper::print_benchmark_timing(WARMUP, BATCHES, ITER);

        const auto v5 = [&] {
            launch_sgemm_v5(dA, dB, dC);
            CUDA_CHECK(cudaGetLastError());
        };
        const auto blas = [&] {
            const float alpha = 1.f, beta = 0.f;
            // Column-major C^T = B^T A^T implements row-major C = A B.
            CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K, &alpha, dB, N_PAD, dA, K_PAD, &beta, dRef, N_PAD));
            CUDA_CHECK(cudaGetLastError());
        };

        printf("Correctness: v5 vs cuBLAS (atol=rtol=1e-2)\n");
        CUDA_CHECK(cudaMemset(dC, 0xff, countC * sizeof(float)));
        CUDA_CHECK(cudaMemset(dRef, 0xff, countC * sizeof(float)));
        v5();
        CUDA_CHECK(cudaDeviceSynchronize());
        blas();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(output.data(), dC, countC * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(reference.data(), dRef, countC * sizeof(float), cudaMemcpyDeviceToHost));
        validate(output, reference);

        for (int i = 0; i < 50; ++i) v5();
        CUDA_CHECK(cudaDeviceSynchronize());
        sleep(1);
        v5_samples = cuda_helper::benchmark_samples<BATCHES>(WARMUP, ITER, v5);
        cublas_samples = cuda_helper::benchmark_samples<BATCHES>(WARMUP, ITER, blas);
        v5_stats = cuda_helper::timing_statistics(v5_samples);
        cublas_stats = cuda_helper::timing_statistics(cublas_samples);
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        result = EXIT_FAILURE;
    }

    if (handle) {
        try { CUBLAS_CHECK(cublasDestroy(handle)); }
        catch (const std::exception& error) {
            fprintf(stderr, "%s\n", error.what());
            result = EXIT_FAILURE;
        }
    }
    const auto release = [&result](float* buffer) {
        if (!buffer) return;
        try { CUDA_CHECK(cudaFree(buffer)); }
        catch (const std::exception& error) {
            fprintf(stderr, "%s\n", error.what());
            result = EXIT_FAILURE;
        }
    };
    release(dA);
    release(dB);
    release(dC);
    release(dRef);
    if (result == EXIT_SUCCESS) {
        constexpr double FLOPS = 2.0 * M * N * K;
        printf("\nResults\n");
        cuda_helper::print_benchmark_result("sgemm_v5", v5_samples, v5_stats,
            FLOPS / (v5_stats.median * 1e6), "GFLOP/s", cublas_stats.median / v5_stats.median);
        cuda_helper::print_benchmark_result("cuBLAS", cublas_samples, cublas_stats,
            FLOPS / (cublas_stats.median * 1e6), "GFLOP/s", 1.0);
    }
    return result;
}
