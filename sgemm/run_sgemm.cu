#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string_view>
#include <vector>

#include <cudaHelper/cuda_check.cuh>
#include <sgemm_reference.cuh>

int main(int argc, char** argv) {
    const std::string_view option = argc == 2 ? argv[1] : "";
    if (option == "--help") {
        printf("Usage: %s [--profile]\n", argv[0]);
        printf("  --profile  Run one %s launch with seeded inputs (M=%d K=%d N=%d).\n", RUN_KERNEL, M, K, N);
        return EXIT_SUCCESS;
    }
    const bool profile = option == "--profile";
    if (argc != 1 && !profile) {
        fprintf(stderr, "Usage: %s [--profile]\n", argv[0]);
        return EXIT_FAILURE;
    }

#ifdef SGEMM_VERIFY_STANDALONE
    const bool verify = !profile;
#else
    constexpr bool verify = false;
#endif

    try {
        constexpr size_t count_a = static_cast<size_t>(M) * K_PAD;
        constexpr size_t count_b = static_cast<size_t>(K) * N_PAD;
        constexpr size_t count_c = static_cast<size_t>(M) * N_PAD;
        constexpr size_t bytes_a = count_a * sizeof(float);
        constexpr size_t bytes_b = count_b * sizeof(float);
        constexpr size_t bytes_c = count_c * sizeof(float);

        if (profile) {
            srand48(2026);
            printf("%s M=%d K=%d N=%d seed=2026 mode=profile\n", RUN_KERNEL, M, K, N);
            fflush(stdout);
        }

        std::vector<float> a(count_a), b(count_b);
        random_m(M, K_PAD, a.data());
        random_m(K, N_PAD, b.data());

        float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
        CUDA_CHECK(cudaMalloc(&d_a, bytes_a));
        const std::unique_ptr<float, decltype(&cudaFree)> device_a(d_a, cudaFree);
        CUDA_CHECK(cudaMalloc(&d_b, bytes_b));
        const std::unique_ptr<float, decltype(&cudaFree)> device_b(d_b, cudaFree);
        CUDA_CHECK(cudaMalloc(&d_c, bytes_c));
        const std::unique_ptr<float, decltype(&cudaFree)> device_c(d_c, cudaFree);
        CUDA_CHECK(cudaMemcpy(d_a, a.data(), bytes_a, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b, b.data(), bytes_b, cudaMemcpyHostToDevice));

        std::vector<float> reference(verify ? count_c : 0);
        if (verify) {
            sgemm_cpu(a.data(), b.data(), reference.data());
        }

        RUN_LAUNCH(d_a, d_b, d_c);
        CUDA_CHECK(cudaGetLastError());
        if (!verify) {
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            return EXIT_SUCCESS;
        }

        std::vector<float> output(count_c);
        CUDA_CHECK(cudaMemcpy(output.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
        return sgemm_cmp(reference.data(), output.data()) ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
