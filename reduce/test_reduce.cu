#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string_view>
#include <vector>

#include <cudaHelper/cuda_check.cuh>
#include <reduce_reference.cuh>

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s LOGICAL_LENGTH\n", argv[0]);
        return EXIT_FAILURE;
    }
    const std::string_view arg(argv[1]);
    int length = 0;
    const auto [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), length);
    if (error != std::errc{} || end != arg.data() + arg.size() || length <= 0 || length > N_PADDED) {
        fprintf(stderr, "Expected a logical length between 1 and %d, got %s\n", N_PADDED, argv[1]);
        return EXIT_FAILURE;
    }

    constexpr int items_per_block = THREAD_PER_BLOCK * REDUCE_VALUES_PER_THREAD;
    constexpr int blocks = N_PADDED / items_per_block;
    constexpr size_t input_bytes = static_cast<size_t>(N_PADDED) * sizeof(float);
    constexpr size_t output_bytes = static_cast<size_t>(blocks) * sizeof(float);
    printf("%s N=%d N_PADDED=%d items_per_block=%d\n", TEST_KERNEL, length, N_PADDED, items_per_block);
    fflush(stdout);

    try {
        std::vector<float> input(N_PADDED), output(blocks), reference(blocks);
        srand48(2026);
        for (int i = 0; i < length; ++i) {
            input[i] = 2.0f * static_cast<float>(drand48()) - 1.0f;
        }
        reduce_cpu(items_per_block, input.data(), reference.data());

        float* data = nullptr;
        CUDA_CHECK(cudaMalloc(&data, input_bytes + output_bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
        float* d_input = device_data.get();
        float* d_output = d_input + N_PADDED;

        CUDA_CHECK(cudaMemcpy(d_input, input.data(), input_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_output, 0xff, output_bytes));
        REDUCE_LAUNCH(d_input, d_output, THREAD_PER_BLOCK);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(output.data(), d_output, output_bytes, cudaMemcpyDeviceToHost));

        int bad_count = 0;
        float max_abs_err = 0.0f;
        for (int i = 0; i < blocks; ++i) {
            const float abs_err = std::abs(output[i] - reference[i]);
            if (!std::isfinite(abs_err) || abs_err > REDUCE_ABS_TOLERANCE) {
                if (++bad_count <= 10) {
                    printf("BLOCK %d gpu=%e ref=%e\n", i, output[i], reference[i]);
                }
            }
            max_abs_err = std::max(max_abs_err, abs_err);
        }
        printf("RESULT %s\nMAX_ABS %.8e\nBAD_COUNT %d\n",
            bad_count == 0 ? "PASS" : "FAIL", max_abs_err, bad_count);
        return bad_count == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
