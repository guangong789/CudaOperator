#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cublas_v2.h>
#include <unistd.h>
#include <cudaHelper/cuda_event_timer.cuh>
#include <cudaHelper/timing_statistics.hpp>
#include "sgemm_ampere.cuh"
#include "sgemm_global.cuh"

namespace {
constexpr int WARMUP = 20, ITER = 200, BATCHES = 5;
using Samples = std::array<double, BATCHES>;
struct Case {
    const char* name;
    int m, k, n, lda, ldb, ldc;
    bool constant;
};

void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
}
#define BLAS_CHECK(call) check_blas((call), #call)

void compare(const char* name, const Case& shape, const std::vector<float>& output,
    const std::vector<float>& reference) {
    double max_abs = 0;
    size_t mismatches = 0;
    for (int row = 0; row < shape.m; ++row) {
        for (int col = 0; col < shape.n; ++col) {
            const float actual = output[static_cast<size_t>(row) * shape.ldc + col];
            const float expected = reference[static_cast<size_t>(row) * shape.n + col];
            if (!std::isfinite(actual) || !std::isfinite(expected))
                throw std::runtime_error(std::string(name) + ": non-finite logical output/reference");
            const float error = std::fabs(actual - expected);
            max_abs = std::max(max_abs, static_cast<double>(error));
            // 沿用现有 SGEMM 的 atol=rtol=1e-2，只比较逻辑 C，不检查 padding。
            if (error > 1e-2f + 1e-2f * std::fabs(expected)) ++mismatches;
        }
    }
    printf("%s max_abs=%.9g mismatches=%zu\n", name, max_abs, mismatches);
    if (mismatches) throw std::runtime_error(std::string(name) + ": correctness failure");
}

void run_case(const Case& s, const std::array<float*, 5>& d, cublasHandle_t handle,
    bool check_v5) {
    // CPU reference 读取紧凑的逻辑矩阵，与 GPU 的物理补齐布局分开。
    std::vector<float> logical_a(static_cast<size_t>(s.m) * s.k);
    std::vector<float> logical_b(static_cast<size_t>(s.k) * s.n);
    std::mt19937 random(2026);
    const auto value = [&] { return static_cast<float>(random() >> 8) / 8388608.f - 1.f; };
    for (float& x : logical_a) x = s.constant ? 1.f : value();
    for (float& x : logical_b) x = s.constant ? 1.f : value();
    // padding 使用有限哨兵值，用于发现小规模补齐测试中误读 padding 的情况。
    // GPU 内存的分配和访问均按实际物理行跨度进行。
    std::vector<float> a(static_cast<size_t>(s.m) * s.lda, 123.25f);
    std::vector<float> b(static_cast<size_t>(s.k) * s.ldb, -91.5f);
    std::vector<float> output(static_cast<size_t>(s.m) * s.ldc);
    std::vector<float> reference(static_cast<size_t>(s.m) * s.n);
    for (int row = 0; row < s.m; ++row)
        std::copy_n(logical_a.data() + static_cast<size_t>(row) * s.k, s.k,
            a.data() + static_cast<size_t>(row) * s.lda);
    for (int row = 0; row < s.k; ++row)
        std::copy_n(logical_b.data() + static_cast<size_t>(row) * s.n, s.n,
            b.data() + static_cast<size_t>(row) * s.ldb);
    CUDA_CHECK(cudaMemcpy(d[0], a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d[1], b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d[2], 0xff, output.size() * sizeof(float)));
    launch_sgemm_ampere(d[0], d[1], d[2], s.m, s.k, s.n, s.lda, s.ldb, s.ldc);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d[2], output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    printf("%s M=%d K=%d N=%d lda=%d ldb=%d ldc=%d seed=2026\n",
        s.name, s.m, s.k, s.n, s.lda, s.ldb, s.ldc);
    if (!handle) {
        for (int row = 0; row < s.m; ++row) {
            for (int col = 0; col < s.n; ++col) {
                double sum = 0;
                for (int inner = 0; inner < s.k; ++inner)
                    sum += static_cast<double>(logical_a[static_cast<size_t>(row) * s.k + inner])
                        * logical_b[static_cast<size_t>(inner) * s.n + col];
                reference[static_cast<size_t>(row) * s.n + col] = static_cast<float>(sum);
                if (s.constant && sum != s.k) throw std::runtime_error("Invalid analytic C=K fixture");
            }
        }
    } else {
        // 大矩阵使用 pedantic FP32 cuBLAS 作对照，验证两种实现的一致性。
        const float alpha = 1.f, beta = 0.f;
        CUDA_CHECK(cudaMemset(d[3], 0xff, output.size() * sizeof(float)));
        BLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, s.n, s.m, s.k,
            &alpha, d[1], s.ldb, d[0], s.lda, &beta, d[3], s.ldc));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> physical(output.size());
        CUDA_CHECK(cudaMemcpy(physical.data(), d[3], physical.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int row = 0; row < s.m; ++row)
            std::copy_n(physical.data() + static_cast<size_t>(row) * s.ldc, s.n,
                reference.data() + static_cast<size_t>(row) * s.n);
    }
    compare("ampere", s, output, reference);
    CUDA_CHECK(cudaMemset(d[2], 0xff, output.size() * sizeof(float)));
    launch_sgemm_ampere_double_buffer(d[0], d[1], d[2], s.m, s.k, s.n, s.lda, s.ldb, s.ldc);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(output.data(), d[2], output.size() * sizeof(float), cudaMemcpyDeviceToHost));
    compare("ampere_double", s, output, reference);
    if (check_v5) {
        CUDA_CHECK(cudaMemset(d[4], 0xff, output.size() * sizeof(float)));
        launch_sgemm_v5(d[0], d[1], d[4]);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(output.data(), d[4], output.size() * sizeof(float), cudaMemcpyDeviceToHost));
        compare("v5", s, output, reference);
    }
}

template<class Operation>
Samples measure(Operation&& launch) {
    cuda_helper::CudaEventTimer timer;
    for (int i = 0; i < WARMUP; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    Samples samples;
    for (double& sample : samples) {
        const float elapsed = timer.measure_ms(nullptr, [&] {
            for (int i = 0; i < ITER; ++i) launch();
        });
        if (!std::isfinite(elapsed) || elapsed <= 0.f) throw std::runtime_error("Invalid Event duration");
        sample = static_cast<double>(elapsed) / ITER;
    }
    timer.close();
    return samples;
}

void report(const char* name, const Samples& samples, const cuda_helper::TimingStatistics& s) {
    printf("%s median_ms=%.9g mean=%.9g min=%.9g max=%.9g population_sd=%.9g GFLOPS=%.9g\n",
        name, s.median, s.mean, s.min, s.max, s.stddev, 2.0 * M * N * K / (s.median * 1e6));
    printf("  samples_ms=[");
    for (size_t i = 0; i < samples.size(); ++i) printf("%s%.17g", i ? ", " : "", samples[i]);
    printf("]\n");
}

template<class Call>
void expect_rejected(const char* label, Call&& call) {
    try { call(); }
    catch (const std::invalid_argument& error) {
        printf("Rejected %s: %s\n", label, error.what());
        return;
    }
    throw std::runtime_error(std::string("Unsupported argument accepted: ") + label);
}
}  // 匿名命名空间

int main(int argc, char** argv) {
    bool small_only = false, benchmark = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--small-only")) small_only = true;
        else if (!std::strcmp(argv[i], "--benchmark")) benchmark = true;
        else { fprintf(stderr, "Usage: sgemm_ampere [--small-only | --benchmark]\n"); return EXIT_FAILURE; }
    }
    if (small_only && benchmark) { fprintf(stderr, "Benchmark requires the full workload\n"); return EXIT_FAILURE; }
    std::array<float*, 5> d{};
    cublasHandle_t handle = nullptr;
    Samples v5_samples{}, ampere_samples{}, double_samples{};
    cuda_helper::TimingStatistics v5_stats{}, ampere_stats{}, double_stats{};
    int result = EXIT_SUCCESS;
    try {
        int device = 0, runtime = 0;
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&props, device));
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
        if (props.major < 8) throw std::runtime_error("sgemm_ampere requires sm_80+");
        printf("GPU=%s CC=%d.%d CUDA_runtime=%d build=%s\n", props.name, props.major, props.minor,
            runtime, SGEMM_AMPERE_BUILD_CONFIG);
        printf("FP32; default stream; tolerance atol=rtol=1e-2; small reference=double CPU\n");
        std::vector<Case> cases = {{"aligned random", 64, 16, 64, 16, 64, 64, false},
            {"padded random", 128, 32, 128, 40, 136, 136, false},
            {"three K tiles, padded", 128, 48, 128, 56, 136, 136, false},
            {"four K tiles", 128, 64, 128, 64, 128, 128, false},
            {"larger aligned", 256, 128, 256, 128, 256, 256, false},
            {"constant C=K", 64, 16, 64, 16, 64, 64, true}};
        if (!small_only) cases.push_back({"large cuBLAS", M, K, N, K_PAD, N_PAD, N_PAD, false});
        size_t max_a = 0, max_b = 0, max_c = 0;
        for (const Case& s : cases) {
            max_a = std::max(max_a, static_cast<size_t>(s.m) * s.lda);
            max_b = std::max(max_b, static_cast<size_t>(s.k) * s.ldb);
            max_c = std::max(max_c, static_cast<size_t>(s.m) * s.ldc);
        }
        const std::array<size_t, 5> sizes = {max_a, max_b, max_c, max_c, max_c};
        for (size_t i = 0; i < d.size(); ++i) CUDA_CHECK(cudaMalloc(&d[i], sizes[i] * sizeof(float)));
        if (!small_only) {
            BLAS_CHECK(cublasCreate(&handle));
            BLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
            BLAS_CHECK(cublasSetStream(handle, nullptr));
            BLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
            printf("Large reference: cuBLAS CUBLAS_PEDANTIC_MATH, alpha=1 beta=0\n");
        }
        for (size_t i = 0; i < cases.size(); ++i) {
            const bool large = !small_only && i == cases.size() - 1;
            run_case(cases[i], d, large ? handle : nullptr, large && benchmark);
        }
        for (auto operation : {launch_sgemm_ampere, launch_sgemm_ampere_double_buffer}) {
            printf("Contract checks: %s\n", operation == launch_sgemm_ampere ? "single" : "double");
            const auto launch = [&](int m, int k, int n, int lda, int ldb, int ldc, const float* a) {
                operation(a, d[1], d[2], m, k, n, lda, ldb, ldc);
            };
            expect_rejected("M tail", [&] { launch(63, 16, 64, 16, 64, 64, d[0]); });
            expect_rejected("K tail", [&] { launch(64, 15, 64, 16, 64, 64, d[0]); });
            expect_rejected("N tail", [&] { launch(64, 16, 65, 16, 68, 68, d[0]); });
            expect_rejected("zero dimension", [&] { launch(0, 16, 64, 16, 64, 64, d[0]); });
            expect_rejected("short lda", [&] { launch(64, 16, 64, 12, 64, 64, d[0]); });
            expect_rejected("unaligned stride", [&] { launch(64, 16, 64, 17, 64, 64, d[0]); });
            expect_rejected("unaligned pointer", [&] { launch(64, 16, 64, 16, 64, 64, d[0] + 1); });
            expect_rejected("null pointer", [&] { launch(64, 16, 64, 16, 64, 64, nullptr); });
            expect_rejected("grid.y overflow", [&] { launch(64 * 65536, 16, 64, 16, 64, 64, d[0]); });
        }
        if (benchmark) {
            const auto v5 = [&] { launch_sgemm_v5(d[0], d[1], d[4]); CUDA_CHECK(cudaGetLastError()); };
            const auto ampere = [&] { launch_sgemm_ampere(d[0], d[1], d[2], M, K, N, K_PAD, N_PAD, N_PAD); };
            const auto double_buffer = [&] { launch_sgemm_ampere_double_buffer(d[0], d[1], d[2], M, K, N, K_PAD, N_PAD, N_PAD); };
            printf("Event-bracketed checked submissions; order=v5,ampere,ampere_double; preparation=50 v5 + sync + 1s; warmup=%d batches=%d operations/batch=%d\n", WARMUP, BATCHES, ITER);
            for (int i = 0; i < 50; ++i) v5();
            CUDA_CHECK(cudaDeviceSynchronize());
            sleep(1);
            v5_samples = measure(v5);
            ampere_samples = measure(ampere);
            double_samples = measure(double_buffer);
            v5_stats = cuda_helper::timing_statistics(v5_samples);
            ampere_stats = cuda_helper::timing_statistics(ampere_samples);
            double_stats = cuda_helper::timing_statistics(double_samples);
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        result = EXIT_FAILURE;
    }
    // 尝试释放所有资源；任何一次清理失败都会阻止成功的性能结果输出。
    if (handle) {
        try { BLAS_CHECK(cublasDestroy(handle)); }
        catch (const std::exception& error) { fprintf(stderr, "%s\n", error.what()); result = EXIT_FAILURE; }
    }
    for (float* ptr : d) {
        if (!ptr) continue;
        try { CUDA_CHECK(cudaFree(ptr)); }
        catch (const std::exception& error) { fprintf(stderr, "%s\n", error.what()); result = EXIT_FAILURE; }
    }
    if (result == EXIT_SUCCESS) {
        printf("ALL CHECKS PASS\n");
        if (benchmark) {
            report("v5", v5_samples, v5_stats);
            report("ampere", ampere_samples, ampere_stats);
            report("ampere_double", double_samples, double_stats);
            printf("ampere/v5 throughput ratio=%.9g\n", v5_stats.median / ampere_stats.median);
            printf("double/single throughput ratio=%.9g; double/v5=%.9g\n",
                ampere_stats.median / double_stats.median, v5_stats.median / double_stats.median);
        }
    }
    return result;
}
