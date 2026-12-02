#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <vector>
#include <unistd.h>

#include <cudaHelper/benchmark.cuh>
#include <flash_attention_global.cuh>

#ifndef FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG
#define FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG ""
#endif

namespace {
    constexpr int BM_BATCH_SIZE{4};
    constexpr int BM_HEAD_NUM{8};
    constexpr int BM_SEQ_LEN{1024};
    constexpr int BM_HEAD_DIM{64};
    constexpr int WARMUP{20};
    constexpr int ITER{20};
    constexpr int BATCHES{5};
    constexpr long SEED{2026};

    double calc_tflops(double ms, bool causal) {
        const double score_count = causal
            ? static_cast<double>(BM_SEQ_LEN) * (BM_SEQ_LEN + 1) / 2.0
            : static_cast<double>(BM_SEQ_LEN) * BM_SEQ_LEN;
        const double flop = 4.0 * BM_BATCH_SIZE * BM_HEAD_NUM * score_count * BM_HEAD_DIM;
        return flop / (ms * 1e9);
    }
}

int main() {
    constexpr size_t count = static_cast<size_t>(BM_BATCH_SIZE)
        * BM_HEAD_NUM * BM_SEQ_LEN * BM_HEAD_DIM;
    constexpr size_t bytes = count * sizeof(float);

    try {
        std::vector<float> q(count), k(count), v(count);
        srand48(SEED);
        random_tensor(q.data(), count);
        random_tensor(k.data(), count);
        random_tensor(v.data(), count);

        float* data = nullptr;
        CUDA_CHECK(cudaMalloc(&data, 4 * bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
        float* d_q = device_data.get();
        float* d_k = d_q + count;
        float* d_v = d_k + count;
        float* d_output = d_v + count;
        CUDA_CHECK(cudaMemcpy(d_q, q.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, k.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, v.data(), bytes, cudaMemcpyHostToDevice));

        cuda_helper::print_benchmark_header("Flash Attention", FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG);
        printf("Input: B=%d H=%d N=%d D=%d FP32 seed=%ld\n",
            BM_BATCH_SIZE, BM_HEAD_NUM, BM_SEQ_LEN, BM_HEAD_DIM, SEED);
        printf("Baseline: flash_attention_v0 (per attention mode)\n");
        cuda_helper::print_benchmark_timing(WARMUP, BATCHES, ITER);

        const auto launch = [&](bool causal) {
            launch_flash_attention_v0(d_q, d_k, d_v, d_output,
                BM_BATCH_SIZE, BM_HEAD_NUM, BM_SEQ_LEN, BM_HEAD_DIM, causal);
        };
        for (int i = 0; i < 50; ++i) launch(false);
        CUDA_CHECK(cudaDeviceSynchronize());
        sleep(1);

        printf("\nResults\n");
        for (bool causal : {false, true}) {
            const auto samples = cuda_helper::benchmark_samples<BATCHES>(WARMUP, ITER, [&] { launch(causal); });
            const auto stats = cuda_helper::timing_statistics(samples);
            cuda_helper::print_benchmark_result(causal ? "flash_attention_v0 causal" : "flash_attention_v0 non-causal",
                samples, stats, calc_tflops(stats.median, causal), "TFLOP/s", 1.0);
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
