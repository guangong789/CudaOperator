#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <vector>

#include <cudaHelper/cuda_check.cuh>
#include <reduce_global.cuh>

int main() {
    constexpr int items_per_block = THREAD_PER_BLOCK * NUM_PER_THREAD;
    constexpr int blocks = N_PADDED / items_per_block;
    constexpr size_t input_bytes = static_cast<size_t>(N_PADDED) * sizeof(float);
    constexpr size_t output_bytes = static_cast<size_t>(blocks) * sizeof(float);
    constexpr struct {
        const char* name;
        void (*launch)(float*, float*, int);
    } kernels[] = {
        {"reduce_v7", launch_reduce_v7},
        {"CUB", launch_reduce_cub},
    };

    try {
        std::vector<float> input(N_PADDED), output(blocks), reference(blocks);
        srand48(2026);
        for (float& value : input) {
            value = 2.0f * static_cast<float>(drand48()) - 1.0f;
        }

        float* data = nullptr;
        CUDA_CHECK(cudaMalloc(&data, input_bytes + output_bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
        float* d_input = device_data.get();
        float* d_output = d_input + N_PADDED;

        // Exercise both logical lengths with the same compile-time padded extent.
        for (int length : {N_PADDED, N}) {
            std::fill(input.begin() + length, input.end(), 0.0f);
            reduce_cpu(items_per_block, input.data(), reference.data());
            CUDA_CHECK(cudaMemcpy(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice));

            for (const auto& kernel : kernels) {
                printf("%s N=%d N_PADDED=%d\n", kernel.name, length, N_PADDED);
                CUDA_CHECK(cudaMemset(d_output, 0xff, output_bytes));
                kernel.launch(d_input, d_output, THREAD_PER_BLOCK);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaMemcpy(output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));

                const auto finite = [](float value) { return std::isfinite(value); };
                const bool pass = std::ranges::all_of(output, finite)
                    && std::ranges::all_of(reference, finite)
                    && check(output.data(), reference.data(), blocks);
                printf("RESULT %s\n", pass ? "PASS" : "FAIL");
                if (!pass) return EXIT_FAILURE;
            }
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
