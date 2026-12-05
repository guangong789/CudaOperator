#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>

#include <cudaHelper/cuda_check.cuh>
#include <flash_attention_global.cuh>

#ifndef RUN_LAUNCH
#define RUN_LAUNCH launch_flash_attention_v0
#endif
#ifndef RUN_KERNEL
#define RUN_KERNEL "flash_attention_v0"
#endif

namespace {
    struct TestCase {
        int batch;
        int heads;
        int length;
        int dim;
        bool causal = false;
        bool non_blocking = false;
        std::string_view input = "random";
    };

    int positive_int(std::string_view arg) {
        int value = 0;
        const auto [end, error] = std::from_chars(arg.data(), arg.data() + arg.size(), value);
        if (error != std::errc{} || end != arg.data() + arg.size() || value <= 0) {
            throw std::invalid_argument("Dimensions must be positive integers");
        }
        return value;
    }

    bool run_case(const TestCase& test) {
        const auto [batch, heads, length, dim, causal, non_blocking, input] = test;
        if (batch > std::numeric_limits<int>::max() / heads) {
            throw std::invalid_argument("Batch and head count exceed the grid range");
        }
        constexpr size_t max_elements = std::numeric_limits<size_t>::max() / (4 * sizeof(float));
        size_t count = 1;
        for (int extent : {batch, heads, length, dim}) {
            if (count > max_elements / extent) {
                throw std::invalid_argument("Tensor allocation size overflows");
            }
            count *= extent;
        }
        const size_t bytes = count * sizeof(float);
        printf("%s B=%d H=%d N=%d D=%d causal=%s stream=%s input=%.*s\n",
            RUN_KERNEL, batch, heads, length, dim, causal ? "true" : "false", non_blocking ? "non-blocking" : "default",
            static_cast<int>(input.size()), input.data());
#ifdef TEST_FLASH_ATTENTION_V2
        printf("Effective kernel: %s\n", dim == FLASH_ATTENTION_V2_HEAD_DIM ? "flash_attention_v2" : "flash_attention_v1");
#endif
        fflush(stdout);

        std::vector<float> q(count), k(count), v(count), output(count), reference(count);
        if (input != "random") {
            // Logits rise in the second KV tile and fall in the third. The different V
            // values make both softmax rescalings and the causal visibility observable.
            for (size_t row = 0; row < count / dim; ++row) {
                const int position = row % length;
                const size_t base = row * dim;
                q[base] = std::sqrt(static_cast<float>(dim));
                k[base] = input == "constant_tile_max"
                    ? (position % 32 == 0 ? 2.0f : -2.0f)
                    : (position < 32 ? 0.0f : (position < 64 ? 4.0f : -4.0f));
                std::fill_n(v.data() + base, dim, position < 32 ? -0.75f : (position < 64 ? 0.5f : 1.0f));
            }
        } else {
            srand48(42);
            random_tensor(q.data(), count);
            random_tensor(k.data(), count);
            random_tensor(v.data(), count);
        }
        flash_attention_cpu(q.data(), k.data(), v.data(), reference.data(), batch, heads, length, dim, causal);

        cudaStream_t stream = nullptr;
        if (non_blocking) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        }
        std::unique_ptr<CUstream_st, decltype(&cudaStreamDestroy)> stream_handle(stream, cudaStreamDestroy);

        float* data = nullptr;
        CUDA_CHECK(cudaMalloc(&data, 4 * bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
        float* d_q = data;
        float* d_k = d_q + count;
        float* d_v = d_k + count;
        float* d_output = d_v + count;
        CUDA_CHECK(cudaMemcpyAsync(d_q, q.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_k, k.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_v, v.data(), bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_output, 0xff, bytes, stream));
        RUN_LAUNCH(d_q, d_k, d_v, d_output, batch, heads, length, dim, causal, stream);
        CUDA_CHECK(cudaMemcpyAsync(output.data(), d_output, bytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (stream) {
            CUDA_CHECK(cudaStreamDestroy(stream_handle.release()));
        }
        return flash_attention_cmp(output.data(), reference.data(), count);
    }

    bool run_standalone() {
        bool pass = true;
        for (bool causal : {false, true}) {
            pass &= run_case({FA_BATCH_SIZE, FA_HEAD_NUM, FA_SEQ_LEN, FA_HEAD_DIM, causal});
            pass &= run_case({FA_BATCH_SIZE, FA_HEAD_NUM, 67, FA_HEAD_DIM, causal});
            pass &= run_case({2, 3, 67, FA_HEAD_DIM, causal});
        }
        pass &= run_case({2, 3, 67, FA_HEAD_DIM, true, true});
        return pass;
    }

#ifdef TEST_FLASH_ATTENTION_V2
    void check_launch_limits() {
        const auto check = [](int batch, int heads, int length) {
            try {
                RUN_LAUNCH(nullptr, nullptr, nullptr, nullptr, batch, heads, length, FLASH_ATTENTION_V2_HEAD_DIM, false);
            } catch (const std::invalid_argument&) {
                return;
            }
            throw std::runtime_error("Invalid v2 launch was accepted");
        };
        constexpr int int_max = std::numeric_limits<int>::max();
        int device, grid_y_limit;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&grid_y_limit, cudaDevAttrMaxGridDimY, device));
        check(0, 1, 1);
        check(int_max, 2, 1);
        check(int_max, 1, int_max);
        check(grid_y_limit + 1, 1, 1);
    }
#endif
}

int main(int argc, char** argv) {
    try {
#ifdef TEST_FLASH_ATTENTION_V2
        if (argc == 2 && std::string_view(argv[1]) == "--check-launch-limits") {
            check_launch_limits();
            return EXIT_SUCCESS;
        }
#endif
        if (argc == 1) {
            return run_standalone() ? EXIT_SUCCESS : EXIT_FAILURE;
        }
        if (argc != 8) {
            fprintf(stderr, "Usage: %s B H N D MODE STREAM INPUT\n", argv[0]);
            return EXIT_FAILURE;
        }

        const std::string_view mode(argv[5]);
        const std::string_view stream(argv[6]);
        const std::string_view input(argv[7]);
        if ((mode != "causal" && mode != "non_causal") || (stream != "default" && stream != "non_blocking")
            || (input != "random" && input != "changing_tile_max" && input != "constant_tile_max")) {
            throw std::invalid_argument("Unknown attention mode, stream, or input pattern");
        }
        const TestCase test{positive_int(argv[1]), positive_int(argv[2]), positive_int(argv[3]), positive_int(argv[4]),
            mode == "causal", stream == "non_blocking", input};
        return run_case(test) ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }
}
