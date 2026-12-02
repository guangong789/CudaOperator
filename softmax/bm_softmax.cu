#include <cstdio>
#include <cstdlib>
#include <exception>
#include <cuda_runtime.h>
#include <unistd.h>

#include <cudaHelper/benchmark.cuh>
#include <softmax_reference.cuh>

#ifndef SOFTMAX_BENCHMARK_BUILD_CONFIG
#define SOFTMAX_BENCHMARK_BUILD_CONFIG ""
#endif

namespace {
    constexpr int WARMUP = 50;
    constexpr int ITER = 1000;
    constexpr int BATCHES = 5;

    constexpr struct {
        const char* name;
        void (*launch)(float*, float*);
    } KERNELS[] = {
        {"softmax_v0", launch_softmax_v0},
        {"softmax_v1", launch_softmax_v1},
        {"softmax_v2", launch_softmax_v2},
        {"softmax_v3", launch_softmax_v3},
        {"softmax_v4", launch_softmax_v4},
        {"softmax_v5", launch_softmax_v5},
    };
}

int main() {
    constexpr size_t bytes = M * N * sizeof(float);
    float* h_input = (float*)calloc(M * N, sizeof(float));
    if (!h_input) {
        fprintf(stderr, "Softmax benchmark host allocation failed\n");
        return EXIT_FAILURE;
    }

    float* d_input  = nullptr;
    float* d_output = nullptr;
    int result = EXIT_SUCCESS;
    try {
        random_m(M, N, h_input);
        CUDA_CHECK(cudaMalloc(&d_input, bytes));
        CUDA_CHECK(cudaMalloc(&d_output, bytes));
        CUDA_CHECK(cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice));

        cuda_helper::print_benchmark_header("Softmax", SOFTMAX_BENCHMARK_BUILD_CONFIG);
        printf("Input: M=%d N=%d FP32\n", M, N);
        printf("Baseline: %s\n", KERNELS[0].name);
        cuda_helper::print_benchmark_timing(WARMUP, BATCHES, ITER);

        for (int i = 0; i < 50; ++i) {
            launch_softmax_v0(d_input, d_output);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        sleep(1);

        printf("\nResults (effective bandwidth)\n");
        double baseline_ms = 0.0;
        for (const auto& kernel : KERNELS) {
            const auto samples = cuda_helper::benchmark_samples<BATCHES>(WARMUP, ITER, [&] {
                kernel.launch(d_input, d_output);
                CUDA_CHECK(cudaGetLastError());
            });
            const auto stats = cuda_helper::timing_statistics(samples);
            if (baseline_ms == 0.0) baseline_ms = stats.median;
            cuda_helper::print_benchmark_result(kernel.name, samples, stats,
                2.0 * bytes / (stats.median * 1e6), "GB/s", baseline_ms / stats.median);
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        result = EXIT_FAILURE;
    }

    const auto release = [&result](float* buffer) {
        if (buffer) {
            try {
                CUDA_CHECK(cudaFree(buffer));
            } catch (const std::exception& error) {
                fprintf(stderr, "%s\n", error.what());
                result = EXIT_FAILURE;
            }
        }
    };
    release(d_input);
    release(d_output);
    free(h_input);

    return result;
}
