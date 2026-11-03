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

#include <cudaHelper/cuda_event_timer.cuh>
#include <cudaHelper/timing_statistics.hpp>
#include <sgemm_global.cuh>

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

template<class Operation>
Samples benchmark(Operation&& operation) {
    cuda_helper::CudaEventTimer timer;
    for (int i = 0; i < WARMUP; ++i) operation();
    CUDA_CHECK(cudaDeviceSynchronize());

    Samples samples;
    for (double& sample : samples) {
        // Checked submissions can affect pacing; Event time can include GPU idle
        // gaps. There are no per-operation Events or synchronization calls here.
        const float total_ms = timer.measure_ms(nullptr, [&] {
            for (int i = 0; i < ITER; ++i) operation();
        });
        if (!std::isfinite(total_ms) || total_ms <= 0.f) {
            throw std::runtime_error("SGEMM benchmark received an invalid elapsed time");
        }
        sample = static_cast<double>(total_ms) / ITER;
    }
    timer.close();
    return samples;
}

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
    // Reuse the existing logical-C traversal and atol=rtol=1e-2 policy only
    // after rejecting non-finite values (including any unwritten poisoned C).
    if (!sgemm_cmp(reference.data(), output.data())) {
        throw std::runtime_error("SGEMM v5/cuBLAS correctness preflight failed");
    }
}

void report(const char* name, const Samples& samples, const cuda_helper::TimingStatistics& stats) {
    // Two FLOPs per multiply-add over logical matrix dimensions.
    const double gflops = 2.0 * M * N * K / (stats.median * 1e6);
    printf("%-12s time(median)=%.9g ms GFLOPS=%.9g\n", name, stats.median, gflops);
    printf("  count=%zu mean=%.9g min=%.9g max=%.9g stddev(population)=%.9g ms\n",
        stats.count, stats.mean, stats.min, stats.max, stats.stddev);
    printf("  samples_ms=[");
    for (size_t i = 0; i < samples.size(); ++i) {
        printf("%s%.17g", i ? ", " : "", samples[i]);
    }
    printf("]\n");
}

}  // namespace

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
        int device = 0, runtime_version = 0, cublas_version = 0;
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
        CUBLAS_CHECK(cublasGetVersion(handle, &cublas_version));
        printf("===== SGEMM v5 vs cuBLAS Benchmark =====\n");
        printf("GPU: %s (device %d), compute capability %d.%d\n",
            properties.name, device, properties.major, properties.minor);
        printf("CUDA Runtime: %d.%d (raw %d); cuBLAS version: %d\n",
            runtime_version / 1000, (runtime_version % 1000) / 10, runtime_version, cublas_version);
#ifdef SGEMM_BENCHMARK_BUILD_CONFIG
        printf("Build configuration: %s\n", SGEMM_BENCHMARK_BUILD_CONFIG[0]
            ? SGEMM_BENCHMARK_BUILD_CONFIG : "unspecified");
#else
        printf("Build configuration: unavailable\n");
#endif
        printf("M=%d K=%d N=%d lda(A)=%d ldb(B)=%d ldc=%d (padded row-major)\n", M, K, N, K_PAD, N_PAD, N_PAD);
        printf("FP32 inputs/output; cuBLAS CUBLAS_PEDANTIC_MATH; alpha=1 beta=0; seed=%ld\n", SEED);
        printf("cuBLAS: opN/opN (N,M,K), B first ld=N_PAD, A second ld=K_PAD, C ld=N_PAD\n");
        printf("Preparation: 50 v5 launches + synchronization + 1s sleep; warmup=%d batches=%d operations/batch=%d\n", WARMUP, BATCHES, ITER);
        printf("Timing scope: Event-bracketed checked submissions; default stream (nullptr), no explicit stream\n");
        printf("Throughput: 2*M*N*K FLOPs / median latency\n");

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

        printf("Correctness preflight: cuBLAS agreement, not an independent CPU proof; atol=rtol=1e-2\n");
        CUDA_CHECK(cudaMemset(dC, 0xff, countC * sizeof(float)));
        CUDA_CHECK(cudaMemset(dRef, 0xff, countC * sizeof(float)));
        v5();
        CUDA_CHECK(cudaDeviceSynchronize());
        blas();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(output.data(), dC, countC * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(reference.data(), dRef, countC * sizeof(float), cudaMemcpyDeviceToHost));
        validate(output, reference);

        printf("Warming up GPU Power State (P-State Transition)...\n");
        for (int i = 0; i < 50; ++i) v5();
        CUDA_CHECK(cudaDeviceSynchronize());
        printf("Stabilizing thermal conditions...\n");
        sleep(1);
        v5_samples = benchmark(v5);
        cublas_samples = benchmark(blas);
        v5_stats = cuda_helper::timing_statistics(v5_samples);
        cublas_stats = cuda_helper::timing_statistics(cublas_samples);
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        result = EXIT_FAILURE;
    }

    // Attempt each cleanup even after earlier failures; publish timings only
    // after both checked Event closes and all normal resource cleanup succeed.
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
        report("sgemm_v5", v5_samples, v5_stats);
        report("cuBLAS", cublas_samples, cublas_stats);
        printf("v5/cuBLAS throughput ratio (median latencies: cuBLAS/v5)=%.9gx\n",
            cublas_stats.median / v5_stats.median);
    }
    return result;
}
