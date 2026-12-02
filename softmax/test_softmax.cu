#include <cmath>
#include <cstdlib>
#include <exception>
#include <memory>
#include <vector>

#include <cudaHelper/cuda_check.cuh>
#include <softmax_reference.cuh>

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "Usage: %s INPUT_PATTERN\n", argv[0]);
        return EXIT_FAILURE;
    }

    try {
        constexpr size_t count = static_cast<size_t>(M) * N;
        constexpr size_t bytes = count * sizeof(float);
        std::vector<float> input(count), output(count), reference(count);
        if (!fill_softmax_input(input.data(), argv[1])) {
            fprintf(stderr, "Unknown softmax input pattern: %s\n", argv[1]);
            return EXIT_FAILURE;
        }
        printf("%s M=%d N=%d input=%s\n", TEST_KERNEL, M, N, argv[1]);
        fflush(stdout);
        softmax_cpu(input.data(), reference.data());

        float* data = nullptr;
        CUDA_CHECK(cudaMalloc(&data, 2 * bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
        float* d_output = data + count;
        CUDA_CHECK(cudaMemcpy(data, input.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_output, 0xff, bytes));
        TEST_LAUNCH(data, d_output);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));

        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(output[i]) || !std::isfinite(reference[i])) {
                fprintf(stderr, "Non-finite output at %zu gpu=%e ref=%e\n", i, output[i], reference[i]);
                return EXIT_FAILURE;
            }
        }
        const bool pass = softmax_cmp(output.data(), reference.data());
        printf("RESULT %s\n", pass ? "PASS" : "FAIL");
        return pass ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
