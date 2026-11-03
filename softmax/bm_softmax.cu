#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <array>
#include <cuda_runtime.h>
#include <stdexcept>
#include <unistd.h>

#include <cudaHelper/cuda_event_timer.cuh>
#include <cudaHelper/timing_statistics.hpp>
#include <softmax_global.cuh>

constexpr int WARMUP = 50;
constexpr int ITER   = 1000;
constexpr int BATCHES = 5;

double calc_bandwidth(double ms) {
    double bytes = 2.0 * M * N * sizeof(float);
    return bytes / (ms * 1e6);
}

double benchmark(const char* name, void (*kernel)(float*, float*), float* d_input, float* d_output, double baseline_ms = -1.0) {
    cuda_helper::CudaEventTimer timer;
    std::array<double, BATCHES> samples;

    for (int i = 0; i < WARMUP; i++) {
        kernel(d_input, d_output);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // Host launch checks can change submission pacing, so this Event-bracketed
    // interval may include GPU idle gaps as well as kernel execution.
    for (double& sample : samples) {
        const float total_ms = timer.measure_ms(nullptr, [&] {
            for (int i = 0; i < ITER; i++) {
                kernel(d_input, d_output);
                CUDA_CHECK(cudaGetLastError());
            }
        });
        if (!std::isfinite(total_ms) || total_ms <= 0.f) {
            throw std::runtime_error("Softmax benchmark received an invalid elapsed time");
        }
        sample = static_cast<double>(total_ms) / ITER;
    }
    timer.close();

    const auto stats = cuda_helper::timing_statistics(samples);
    const double bw = calc_bandwidth(stats.median);

    printf("%-20s time(median)=%.9g ms  BW=%.9g GB/s", name, stats.median, bw);
    if (baseline_ms >= 0.0) {
        printf("  speedup=%.2fx", baseline_ms / stats.median);
    }
    printf("\n  count=%zu mean=%.9g min=%.9g max=%.9g stddev(population)=%.9g ms\n",
        stats.count, stats.mean, stats.min, stats.max, stats.stddev);
    printf("  samples_ms=[");
    for (std::size_t i = 0; i < samples.size(); ++i) {
        printf("%s%.17g", i ? ", " : "", samples[i]);
    }
    printf("]\n");

    return stats.median;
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

        printf("===== Softmax Benchmark =====\n");
        int device = 0;
        int runtime_version = 0;
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
        printf("GPU: %s (device %d), compute capability %d.%d\n",
            properties.name, device, properties.major, properties.minor);
        printf("CUDA Runtime: %d.%d (raw %d)\n", runtime_version / 1000,
            (runtime_version % 1000) / 10, runtime_version);
#ifdef SOFTMAX_BENCHMARK_BUILD_CONFIG
        printf("Build configuration: %s\n", SOFTMAX_BENCHMARK_BUILD_CONFIG[0]
            ? SOFTMAX_BENCHMARK_BUILD_CONFIG : "unspecified");
#else
        printf("Build configuration: unavailable\n");
#endif
        printf("M=%d  N=%d (compile-time); warmup=%d batches=%d launches/batch=%d\n",
            M, N, WARMUP, BATCHES, ITER);
        printf("Timing scope: Event-bracketed checked submissions; stream: default (nullptr, no explicit stream)\n");
        printf("BW: effective 2*M*N*sizeof(float)/median latency; not physical DRAM traffic\n\n");
        printf("Warming up GPU Power State ""(P-State Transition)...\n");
        for (int i = 0; i < 50; i++) {
            launch_softmax_v0(d_input, d_output);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        printf("Stabilizing thermal conditions...\n");
        sleep(1);
        double baseline_ms = benchmark("softmax_v0", launch_softmax_v0, d_input, d_output);
        benchmark("softmax_v1", launch_softmax_v1, d_input, d_output);
        benchmark("softmax_v2", launch_softmax_v2, d_input, d_output);
        benchmark("softmax_v3", launch_softmax_v3, d_input, d_output);
        benchmark("softmax_v4", launch_softmax_v4, d_input, d_output);
        benchmark("softmax_v5", launch_softmax_v5, d_input, d_output);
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
