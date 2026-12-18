#include "cached_test_utils.cuh"

namespace {
    std::vector<Case> cases() {
        std::vector<Case> result;
        auto add = [&](int t, int l) {
            result.push_back({t, l, l, "random"});
            result.push_back({t, l, l + (l % 2 ? 2 : 1), "random"});
        };
        for (int n : {1,15,16,17,31,32,33,63,64,65}) add(n, n);
        for (int n : {2,15,16,17,31,32,33,63,64,65,1024,1025,2048}) add(1, n);
        for (auto mode : {"mean", "constant", "heads", "last"}) {
            result.push_back({33, 33, 39, mode});
            result.push_back({1, 33, 39, mode});
        }
        result.push_back({1, 33, 64, "hand"});
        for (int n : {127,128,129,255,256,257}) add(n,n);
        for (int n : {127,128,129,1023,2047}) add(1,n);
        result.push_back({17,17,2048,"random"});
        result.push_back({17,17,2048,"heads"});
        for (auto mode : {"rescale", "reverse"}) result.push_back({1,33,64,mode});
        for (auto mode : {"first", "middle", "equal", "negative"})
            result.push_back({1,65,79,mode});
        return result;
    }

    int run_cases(cudaStream_t stream, bool small = false) {
        std::mt19937 rng(SEED);
        int runs = 0, failures = 0;
        const auto matrix = small ? std::vector<Case>{{1,1,3,"random"}, {17,17,41,"heads"},
            {1,33,64,"reverse"}, {1,65,79,"negative"}} : cases();
        std::cout << "seed=" << SEED << " shapes/patterns=" << matrix.size() << '\n';
        for (const auto& a : matrix) {
            Inputs x(a, rng);
            Doubles baseline;
            Floats previous;
            for (float poison : {-10000.f, 10000.f}) {
                if (a.c == a.l && poison > 0) continue;
                x.poison(a, poison);
                auto ref = reference(a, x);
                check_reference(a, ref);
                if (!baseline.empty() && baseline != ref) throw std::runtime_error("Tail affected CPU");
                baseline = ref;
                if (stream) {
                    for (cudaStream_t current : {cudaStream_t{}, stream}) {
                        std::cout << a.mode << " T=" << a.t << " L=" << a.l << " C=" << a.c
                                  << " poison=" << poison << " stream=" << (current ? "side" : "default")
                                  << std::flush;
                        auto actual = run_gpu(a, x, current);
                        failures += !compare(actual, ref);
                        if (!previous.empty() && actual != previous)
                            throw std::runtime_error("Output changed with stream or invalid tail");
                        previous = actual;
                        ++runs;
                    }
                    continue;
                } else if (a.mode == "hand") {
                    std::cout << "hand T=1 L=33 C=64 poison=" << poison << " all 256 values=1\n";
                }
                ++runs;
            }
        }
        std::cout << (stream ? "GPU" : "CPU FP64") << " runs=" << runs << " failures=" << failures << '\n';
        return failures ? 1 : 0;
    }

    void invalid_cases() {
        float data[4]{};
        int count = 0;
        auto reject = [&](int h, int t, int l, int c, int null_index = -1, bool alias = false) {
            float* p[] = {data, data+1, data+2, data+3};
            if (null_index >= 0) p[null_index] = nullptr;
            if (alias) p[3] = p[0];
            try {
                launch_flash_attention_cached(p[0], p[1], p[2], p[3], h, t, l, c, nullptr);
            } catch (const std::invalid_argument&) {
                ++count;
                return;
            }
            throw std::runtime_error("Invalid launch accepted");
        };
        for (int i = 0; i < 4; ++i) reject(1, 1, 1, 1, i);
        reject(1, 1, 1, 1, -1, true);
        reject(0, 1, 1, 1);
        reject(-1, 1, 1, 1);
        reject(1, 0, 1, 1);
        reject(1, -1, 1, 1);
        reject(1, 1, 0, 1);
        reject(1, 3, 2, 3);
        reject(1, 2, 3, 4);
        reject(1, 1, 4, 3);
        reject(1, 1, 1, 0);
        constexpr int big = std::numeric_limits<int>::max();
        reject(big, 1, big, big);
        std::cout << "Host argument rejections=" << count << '\n';
    }
}

int main(int argc, char** argv) {
    try {
        const std::string mode = argc == 2 ? argv[1] : "";
        if (mode == "--cpu") return run_cases(nullptr);
        if (mode == "--invalid") { invalid_cases(); return 0; }
        if (mode != "--gpu" && mode != "--small")
            throw std::invalid_argument("Use --cpu, --invalid, --gpu or --small");
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        int result;
        try {
            result = run_cases(stream, mode == "--small");
        } catch (...) {
            CUDA_CHECK(cudaStreamDestroy(stream));
            throw;
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return result;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
