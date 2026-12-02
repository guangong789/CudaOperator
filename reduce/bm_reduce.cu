#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include <cudaHelper/benchmark.cuh>
#include <reduce_reference.cuh>

#ifndef REDUCE_BENCHMARK_BUILD_CONFIG
#define REDUCE_BENCHMARK_BUILD_CONFIG ""
#endif

namespace {
    constexpr int WARMUP = 20;
    constexpr int ITER = 200;
    constexpr int BATCHES = 5;
    constexpr long SEED = 2026;
    constexpr int ITEMS_PER_BLOCK = THREAD_PER_BLOCK * NUM_PER_THREAD;
    constexpr int BLOCKS = N_PADDED / ITEMS_PER_BLOCK;
    constexpr std::size_t INPUT_BYTES = static_cast<std::size_t>(N_PADDED) * sizeof(float);
    constexpr std::size_t OUTPUT_BYTES = BLOCKS * sizeof(float);
}

int main() {
    float* d_input = nullptr;
    float* d_output = nullptr;
    std::array<double, BATCHES> v7_samples{}, cub_samples{};
    cuda_helper::TimingStatistics v7_stats{}, cub_stats{};
    int result = EXIT_SUCCESS;

    try {
        std::vector<float> input(N_PADDED), output(BLOCKS), reference(BLOCKS);
        srand48(SEED);
        for (int i = 0; i < N; ++i) {
            input[i] = 2.0f * static_cast<float>(drand48()) - 1.0f;
        }
        reduce_cpu(ITEMS_PER_BLOCK, input.data(), reference.data());

        CUDA_CHECK(cudaMalloc(&d_input, INPUT_BYTES));
        CUDA_CHECK(cudaMalloc(&d_output, OUTPUT_BYTES));
        CUDA_CHECK(cudaMemcpy(d_input, input.data(), INPUT_BYTES, cudaMemcpyHostToDevice));

        cuda_helper::print_benchmark_header("Reduce", REDUCE_BENCHMARK_BUILD_CONFIG);
        printf("Input: N=%d N_padded=%d threads/block=%d items/thread=%d FP32 seed=%ld\n",
            N, N_PADDED, THREAD_PER_BLOCK, NUM_PER_THREAD, SEED);
        printf("Baseline: CUB\n");
        cuda_helper::print_benchmark_timing(WARMUP, BATCHES, ITER);

        const auto v7 = [&] {
            launch_reduce_v7(d_input, d_output, THREAD_PER_BLOCK);
            CUDA_CHECK(cudaGetLastError());
        };
        const auto cub = [&] {
            launch_reduce_cub(d_input, d_output, THREAD_PER_BLOCK);
            CUDA_CHECK(cudaGetLastError());
        };
        const auto validate = [&](const char* name, const auto& launch) {
            CUDA_CHECK(cudaMemset(d_output, 0xff, OUTPUT_BYTES));
            launch();
            CUDA_CHECK(cudaMemcpy(output.data(), d_output, OUTPUT_BYTES, cudaMemcpyDeviceToHost));
            const bool finite = std::all_of(output.begin(), output.end(),
                [](float value) { return std::isfinite(value); });
            if (!finite || !check(output.data(), reference.data(), BLOCKS)) {
                throw std::runtime_error(std::string(name) + " correctness preflight failed");
            }
        };
        validate("reduce_v7", v7);
        validate("CUB", cub);
        printf("Correctness: v7 and CUB match the CPU reference (atol=0.005)\n");

        v7_samples = cuda_helper::benchmark_samples<BATCHES>(WARMUP, ITER, v7);
        cub_samples = cuda_helper::benchmark_samples<BATCHES>(WARMUP, ITER, cub);
        v7_stats = cuda_helper::timing_statistics(v7_samples);
        cub_stats = cuda_helper::timing_statistics(cub_samples);
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        result = EXIT_FAILURE;
    }

    for (float* buffer : {d_input, d_output}) {
        if (!buffer) continue;
        try {
            CUDA_CHECK(cudaFree(buffer));
        } catch (const std::exception& error) {
            fprintf(stderr, "%s\n", error.what());
            result = EXIT_FAILURE;
        }
    }
    if (result == EXIT_SUCCESS) {
        constexpr double bytes = INPUT_BYTES + OUTPUT_BYTES;
        printf("\nResults (effective bandwidth)\n");
        cuda_helper::print_benchmark_result("reduce_v7", v7_samples, v7_stats,
            bytes / (v7_stats.median * 1e6), "GB/s", cub_stats.median / v7_stats.median);
        cuda_helper::print_benchmark_result("CUB", cub_samples, cub_stats,
            bytes / (cub_stats.median * 1e6), "GB/s", 1.0);
    }
    return result;
}
