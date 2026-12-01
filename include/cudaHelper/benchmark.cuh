#pragma once

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include "cuda_event_timer.cuh"
#include "timing_statistics.hpp"

namespace cuda_helper {
    template<std::size_t Batches, class Operation>
    std::array<double, Batches> benchmark_samples(int warmup, int iterations, Operation&& operation) {
        CudaEventTimer timer;
        for (int i = 0; i < warmup; ++i) operation();
        CUDA_CHECK(cudaDeviceSynchronize());

        std::array<double, Batches> samples;
        for (double& sample : samples) {
            const float total_ms = timer.measure_ms(nullptr, [&] {
                for (int i = 0; i < iterations; ++i) operation();
            });
            if (!std::isfinite(total_ms) || total_ms <= 0.f) {
                throw std::runtime_error("Benchmark received an invalid elapsed time");
            }
            sample = static_cast<double>(total_ms) / iterations;
        }
        timer.close();
        return samples;
    }

    inline void print_benchmark_header(const char* name, const char* build_config) {
        int device = 0, runtime_version = 0;
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));

        printf("===== %s Benchmark =====\n", name);
        printf("GPU: %s (device %d, compute capability %d.%d)\n",
            properties.name, device, properties.major, properties.minor);
        printf("CUDA Runtime: %d.%d (raw %d)\n",
            runtime_version / 1000, (runtime_version % 1000) / 10, runtime_version);
        printf("Build configuration: %s\n", build_config[0] ? build_config : "unspecified");
    }

    inline void print_benchmark_timing(int warmup, int batches, int iterations) {
        printf("Timing: CUDA Events, default stream, warmup=%d batches=%d iterations/batch=%d\n",
            warmup, batches, iterations);
    }

    inline void print_benchmark_result(const char* name, std::span<const double> samples,
        const TimingStatistics& stats, double throughput, const char* unit, double speedup) {
        printf("%-12s median=%.9g ms  throughput=%.9g %s  speedup=%.4fx\n",
            name, stats.median, throughput, unit, speedup);
        printf("  count=%zu  mean=%.9g ms  min=%.9g ms  max=%.9g ms  stddev(population)=%.9g ms\n",
            stats.count, stats.mean, stats.min, stats.max, stats.stddev);
        printf("  samples_ms=[");
        for (std::size_t i = 0; i < samples.size(); ++i) {
            printf("%s%.17g", i ? ", " : "", samples[i]);
        }
        printf("]\n");
    }
}
