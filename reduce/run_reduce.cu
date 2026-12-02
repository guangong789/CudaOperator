#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <vector>

#include <cudaHelper/cuda_check.cuh>
#include <reduce_global.cuh>

int main() {
    constexpr int items_per_block = THREAD_PER_BLOCK * REDUCE_VALUES_PER_THREAD;
    constexpr size_t input_bytes = static_cast<size_t>(N_PADDED) * sizeof(float);
    constexpr size_t output_bytes = static_cast<size_t>(N_PADDED / items_per_block) * sizeof(float);

    try {
        std::vector<float> input(N_PADDED);
        for (int i = 0; i < N; ++i) {
            input[i] = 2.0f * static_cast<float>(drand48()) - 1.0f;
        }

        float* data = nullptr;
        CUDA_CHECK(cudaMalloc(&data, input_bytes + output_bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
        CUDA_CHECK(cudaMemcpy(data, input.data(), input_bytes, cudaMemcpyHostToDevice));
        REDUCE_LAUNCH(data, data + N_PADDED, THREAD_PER_BLOCK);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
