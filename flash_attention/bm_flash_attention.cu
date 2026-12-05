#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <unistd.h>

#include <cudaHelper/benchmark.cuh>
#include <flash_attention_global.cuh>

#ifndef FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG
#define FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG ""
#endif
#ifndef FLASH_ATTENTION_BENCHMARK_CUDA_ARCHITECTURES
#define FLASH_ATTENTION_BENCHMARK_CUDA_ARCHITECTURES ""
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

    struct WorkloadConfig {
        std::string_view version{"v0"};
        int batch{BM_BATCH_SIZE};
        int heads{BM_HEAD_NUM};
        int seq_len{BM_SEQ_LEN};
        int head_dim{BM_HEAD_DIM};
        int warmup{WARMUP};
        bool causal{false};

        std::string_view effective_version() const {
            return version == "v2" && head_dim != FLASH_ATTENTION_V2_HEAD_DIM ? "v1" : version;
        }
    };

    // All versions use the same block size and shared memory capacity per D.
    constexpr int BLOCK_THREADS{128};
    constexpr size_t SHARED_BYTES_PER_DIM{80 * sizeof(float)};

    int parse_count(std::string_view text, int minimum, std::string_view option) {
        int value{};
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        if (error != std::errc{} || end != text.data() + text.size() || value < minimum) {
            throw std::invalid_argument("Invalid integer for " + std::string(option));
        }
        return value;
    }

    WorkloadConfig parse_workload(int argc, char** argv, bool profile) {
        if ((!profile && std::string_view{argv[1]} != "--benchmark") || (argc - 2) % 2 != 0) {
            throw std::invalid_argument("Usage: bm_flash_attention {--profile|--benchmark} --version {v0|v1|v2} "
                "--mode {causal|non_causal} [--batch B] [--heads H] [--seq-len N] [--head-dim D] [--warmup K]");
        }
        WorkloadConfig config;
        if (profile) config.warmup = 0;
        std::set<std::string_view> seen;
        for (int i = 2; i < argc; i += 2) {
            const std::string_view option{argv[i]};
            const std::string_view value{argv[i + 1]};
            if (!seen.insert(option).second) {
                throw std::invalid_argument("Repeated option: " + std::string(option));
            }
            if (option == "--version" && (value == "v0" || value == "v1" || value == "v2")) {
                config.version = value;
            } else if (option == "--mode" && (value == "causal" || value == "non_causal")) {
                config.causal = value == "causal";
            } else if (option == "--batch") {
                config.batch = parse_count(value, 1, option);
            } else if (option == "--heads") {
                config.heads = parse_count(value, 1, option);
            } else if (option == "--seq-len") {
                config.seq_len = parse_count(value, 1, option);
            } else if (option == "--head-dim") {
                config.head_dim = parse_count(value, 1, option);
            } else if (option == "--warmup") {
                config.warmup = parse_count(value, 0, option);
            } else {
                throw std::invalid_argument("Unknown option or value for " + std::string(option));
            }
        }
        if (!seen.contains("--version") || !seen.contains("--mode")) {
            throw std::invalid_argument("Specify --version {v0|v1|v2} and --mode {causal|non_causal}");
        }
        return config;
    }

    size_t checked_product(size_t left, size_t right) {
        if (left > std::numeric_limits<size_t>::max() / right) {
            throw std::invalid_argument("Workload size overflows size_t");
        }
        return left * right;
    }

    cudaDeviceProp validate_workload(const WorkloadConfig& config, size_t heads, size_t rows, size_t bytes) {
        int device{};
        cudaDeviceProp properties{};
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
        const bool tiled = config.effective_version() == "v2";
        const int head_grid_limit = properties.maxGridSize[tiled ? 1 : 0];
        if (heads > static_cast<size_t>(head_grid_limit) ||
            (tiled && (config.seq_len - 1) / FLASH_ATTENTION_V2_BLOCK_Q + 1 > properties.maxGridSize[0])) {
            throw std::invalid_argument("B * H exceeds the grid limit");
        }
        if (BLOCK_THREADS > properties.maxThreadsPerBlock || BLOCK_THREADS > properties.maxThreadsDim[0]) {
            throw std::invalid_argument("The device cannot launch the requested block size");
        }
        if (checked_product(config.head_dim, SHARED_BYTES_PER_DIM) > properties.sharedMemPerBlock) {
            throw std::invalid_argument("D exceeds the dynamic shared memory limit on this device");
        }
        size_t workspace_bytes = 0;
        if (!tiled) {
            int pools_supported{};
            CUDA_CHECK(cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, device));
            if (!pools_supported) {
                throw std::runtime_error("Flash Attention requires CUDA stream-ordered allocation");
            }
            workspace_bytes = checked_product(rows, 2 * sizeof(float));
        }
        size_t free_bytes{}, total_bytes{};
        CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
        if (bytes > free_bytes || workspace_bytes > free_bytes - bytes) {
            throw std::invalid_argument("Input, output and workspace exceed available device memory");
        }
        return properties;
    }

    void print_profile_config(const WorkloadConfig& config, size_t grid, const cudaDeviceProp& properties) {
        int runtime_version{}, driver_api_version{};
        CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
        CUDA_CHECK(cudaDriverGetVersion(&driver_api_version));
        std::cout << "PROFILE_CONFIG {\"version\":" << std::quoted(config.version)
            << ",\"effective_version\":" << std::quoted(config.effective_version()) << ",\"mode\":"
            << std::quoted(config.causal ? "causal" : "non_causal")
            << ",\"batch\":" << config.batch << ",\"heads\":" << config.heads
            << ",\"seq_len\":" << config.seq_len << ",\"head_dim\":" << config.head_dim
            << ",\"warmup\":" << config.warmup << ",\"seed\":" << SEED
            << ",\"dtype\":\"fp32\",\"input\":\"drand48_uniform\",\"stream\":\"default\""
            << ",\"grid_size\":" << grid << ",\"block_size\":" << BLOCK_THREADS
            << ",\"pid\":" << getpid() << ",\"gpu\":" << std::quoted(properties.name)
            << ",\"compute_capability\":\"" << properties.major << '.' << properties.minor << '"'
            << ",\"cuda_runtime\":" << runtime_version << ",\"cuda_driver_api\":" << driver_api_version
            << ",\"nvcc\":\"" << __CUDACC_VER_MAJOR__ << '.' << __CUDACC_VER_MINOR__ << '.' << __CUDACC_VER_BUILD__ << '"'
            << ",\"build_config\":" << std::quoted(FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG)
            << ",\"cuda_architectures\":" << std::quoted(FLASH_ATTENTION_BENCHMARK_CUDA_ARCHITECTURES)
            << '}' << std::endl;
    }

    double calc_tflops(double ms, const WorkloadConfig& config, bool causal) {
        const double length = config.seq_len;
        const double score_count = causal
            ? length * (length + 1.0) / 2.0
            : length * length;
        const double flop = 4.0 * config.batch * config.heads * score_count * config.head_dim;
        return flop / (ms * 1e9);
    }
}

int main(int argc, char** argv) {
    try {
        const bool explicit_workload = argc > 1;
        const bool profile = explicit_workload && std::string_view{argv[1]} == "--profile";
        const WorkloadConfig config = explicit_workload ? parse_workload(argc, argv, profile) : WorkloadConfig{};
        const size_t heads = checked_product(config.batch, config.heads);
        const size_t rows = checked_product(heads, config.seq_len);
        const size_t count = checked_product(rows, config.head_dim);
        const size_t bytes = checked_product(count, sizeof(float));
        const size_t buffer_bytes = checked_product(bytes, 4);
        cudaDeviceProp properties{};
        if (explicit_workload) properties = validate_workload(config, heads, rows, buffer_bytes);

        std::vector<float> q(count), k(count), v(count);
        srand48(SEED);
        random_tensor(q.data(), count);
        random_tensor(k.data(), count);
        random_tensor(v.data(), count);

        float* data = nullptr;
        CUDA_CHECK(cudaMalloc(&data, buffer_bytes));
        const std::unique_ptr<float, decltype(&cudaFree)> device_data(data, cudaFree);
        float* d_q = device_data.get();
        float* d_k = d_q + count;
        float* d_v = d_k + count;
        float* d_output = d_v + count;
        CUDA_CHECK(cudaMemcpy(d_q, q.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_k, k.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v, v.data(), bytes, cudaMemcpyHostToDevice));

        constexpr cudaStream_t stream{nullptr};
        const auto launcher = config.version == "v2" ? launch_flash_attention_v2
            : config.version == "v1" ? launch_flash_attention_v1 : launch_flash_attention_v0;
        const auto launch = [&](bool causal) {
            launcher(d_q, d_k, d_v, d_output,
                config.batch, config.heads, config.seq_len, config.head_dim, causal, stream);
        };
        if (profile) {
            for (int i = 0; i < config.warmup; ++i) launch(config.causal);
            launch(config.causal);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const size_t q_tiles = config.effective_version() == "v2"
                ? (config.seq_len - 1) / FLASH_ATTENTION_V2_BLOCK_Q + 1 : 1;
            const size_t grid = checked_product(heads, q_tiles);
            print_profile_config(config, grid, properties);
            return EXIT_SUCCESS;
        }

        cuda_helper::print_benchmark_header("Flash Attention", FLASH_ATTENTION_BENCHMARK_BUILD_CONFIG);
        printf("Input: B=%d H=%d N=%d D=%d FP32 seed=%ld\n",
            config.batch, config.heads, config.seq_len, config.head_dim, SEED);
        const std::string kernel = "flash_attention_" + std::string(config.effective_version());
        if (config.version != config.effective_version()) {
            printf("Requested %.*s, executing %s (D=%d fallback)\n",
                static_cast<int>(config.version.size()), config.version.data(), kernel.c_str(), config.head_dim);
        }
        printf("Baseline: %s (per attention mode)\n", kernel.c_str());
        cuda_helper::print_benchmark_timing(config.warmup, BATCHES, ITER);

        if (!explicit_workload) {
            for (int i = 0; i < 50; ++i) launch(false);
            CUDA_CHECK(cudaDeviceSynchronize());
            sleep(1);
        }

        printf("\nResults\n");
        const auto measure = [&](bool causal) {
            const auto samples = cuda_helper::benchmark_samples<BATCHES>(config.warmup, ITER, [&] { launch(causal); });
            const auto stats = cuda_helper::timing_statistics(samples);
            const std::string label = kernel + (causal ? " causal" : " non-causal");
            cuda_helper::print_benchmark_result(label.c_str(), samples, stats, calc_tflops(stats.median, config, causal),
                "TFLOP/s", 1.0);
        };
        if (explicit_workload) {
            measure(config.causal);
        } else {
            measure(false);
            measure(true);
        }
    } catch (const std::exception& error) {
        fprintf(stderr, "%s\n", error.what());
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
