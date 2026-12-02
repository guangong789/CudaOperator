#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <string_view>
#include <vector>

#include <cudaHelper/cuda_check.cuh>
#include <softmax_reference.cuh>

int main(int argc, char** argv) {
    const std::string_view option = argc == 2 ? argv[1] : "";
    if (option == "--help") {
        printf("Usage: %s [--profile]\n", argv[0]);
        printf("  --profile  Run one %s launch with seeded input (M=%d N=%d).\n", RUN_KERNEL, M, N);
        return EXIT_SUCCESS;
    }
    const bool profile = option == "--profile";
    if (argc != 1 && !profile) {
        fprintf(stderr, "Usage: %s [--profile]\n", argv[0]);
        return EXIT_FAILURE;
    }

#ifdef SOFTMAX_VERIFY_STANDALONE
    const bool verify = !profile;
#else
    constexpr bool verify = false;
#endif

    try {
        constexpr size_t count = static_cast<size_t>(M) * N;
        constexpr size_t bytes = count * sizeof(float);
        std::vector<float> input(count);
        if (profile) {
            printf("%s M=%d N=%d seed=2026 mode=profile\n", RUN_KERNEL, M, N);
            fflush(stdout);
        }

        float *d_input = nullptr, *d_output = nullptr;
        CUDA_CHECK(cudaMalloc(&d_input, bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_input(d_input, cudaFree);
        CUDA_CHECK(cudaMalloc(&d_output, bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_output(d_output, cudaFree);

        const auto launch = [&](bool check_output) {
            CUDA_CHECK(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));
            if (check_output) {
                CUDA_CHECK(cudaMemset(d_output, 0xff, bytes));
            }
            RUN_LAUNCH(d_input, d_output);
            CUDA_CHECK(cudaGetLastError());
        };

        if (!verify) {
            if (profile) {
                fill_softmax_input(input.data(), "random");
            } else {
                random_m(M, N, input.data());
            }
            launch(false);
            CUDA_CHECK(cudaStreamSynchronize(nullptr));
            return EXIT_SUCCESS;
        }

        constexpr struct {
            const char* pattern;
            const char* label;
        } cases[] = {
            {"random", "seeded random [-1,1]"},
            {"constant", "constant 2"},
            {"wide_logits", "mixed logits [-1000,1000]"},
        };
        std::vector<float> output(count), reference(count);
        bool all_pass = true;
        for (const auto& [pattern, label] : cases) {
            fill_softmax_input(input.data(), pattern);
            printf("===== %s (M=%d, N=%d) =====\n", label, M, N);
            softmax_cpu(input.data(), reference.data());
            launch(true);
            CUDA_CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));

            const auto invalid = std::find_if(output.begin(), output.end(), [](float value) {
                return !std::isfinite(value);
            });
            if (invalid != output.end()) {
                const size_t index = invalid - output.begin();
                fprintf(stderr, "Non-finite value at %zu: gpu=%e ref=%e\n", index, *invalid, reference[index]);
            }
            const bool pass = invalid == output.end() && softmax_cmp(output.data(), reference.data());
            printf("CASE RESULT: %s\n", pass ? "PASS" : "FAIL");
            all_pass &= pass;
        }
        return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
