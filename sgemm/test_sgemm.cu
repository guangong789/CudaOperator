#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <vector>

#include <cudaHelper/cuda_check.cuh>
#include <sgemm_reference.cuh>

int main() {
    constexpr size_t count_a = static_cast<size_t>(M) * K_PAD;
    constexpr size_t count_b = static_cast<size_t>(K) * N_PAD;
    constexpr size_t count_c = static_cast<size_t>(M) * N_PAD;
    constexpr size_t bytes_a = count_a * sizeof(float);
    constexpr size_t bytes_b = count_b * sizeof(float);
    constexpr size_t bytes_c = count_c * sizeof(float);

    printf("%s M=%d K=%d N=%d\n", TEST_KERNEL, M, K, N);
    fflush(stdout);
    try {
        std::vector<float> a(count_a), b(count_b), output(count_c), reference(count_c);
        srand48(2026);
        random_m(M, K_PAD, a.data());
        random_m(K, N_PAD, b.data());
        sgemm_cpu(a.data(), b.data(), reference.data());

        float* data = nullptr;
        CUDA_CHECK(cudaMalloc(&data, bytes_a + bytes_b + bytes_c));
        const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
        float* d_a = device_data.get();
        float* d_b = d_a + count_a;
        float* d_c = d_b + count_b;
        CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes_b, cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemset(d_c, 0xff, bytes_c));
        TEST_LAUNCH(d_a, d_b, d_c);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(output.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));

        for (int row = 0; row < M; ++row) {
            for (int col = 0; col < N; ++col) {
                const size_t index = static_cast<size_t>(row) * N_PAD + col;
                if (!std::isfinite(output[index]) || !std::isfinite(reference[index])) {
                    fprintf(stderr, "Non-finite C[%d,%d] gpu=%e ref=%e\n",
                        row, col, output[index], reference[index]);
                    return EXIT_FAILURE;
                }
            }
        }
        return sgemm_cmp(reference.data(), output.data()) ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
