#include "cached_test_utils.cuh"
#include <flash_attention_decode_api.cuh>
#include <array>

namespace {
    constexpr DecodeLauncher paths[] = {nullptr, launch_flash_attention_decode_v1,
                                        launch_flash_attention_decode_v2};

    void invalid_cases(DecodeLauncher launch) {
        float data[4]{};
        int count = 0;
        auto reject = [&](int h, int l, int c, int missing = -1, int alias = -1) {
            float* p[] = {data, data+1, data+2, data+3};
            if (missing >= 0) p[missing] = nullptr;
            if (alias >= 0) p[3] = p[alias];
            try {
                launch(p[0], p[1], p[2], p[3], h, l, c, nullptr);
            } catch (const std::invalid_argument&) {
                ++count;
                return;
            }
            throw std::runtime_error("Invalid decode accepted");
        };
        for (int i = 0; i < 4; ++i) reject(1,1,1,i);
        for (int i = 0; i < 3; ++i) reject(1,1,1,-1,i);
        reject(0,1,1);
        reject(-1,1,1);
        reject(1,0,1);
        reject(1,-1,1);
        reject(1,2,1);
        reject(1,1,0);
        constexpr int big = std::numeric_limits<int>::max();
        reject(big,big,big);
        std::cout << "rejections=" << count << '\n';
    }

    std::vector<Case> matrix(bool small) {
        if (small) return {{1,4,4,"random"}, {1,5,11,"rescale"}, {1,6,9,"random"},
                           {1,7,7,"random"}, {1,33,64,"reverse"}};
        std::vector<Case> cases;
        for (int h : {1,4,8}) {
            for (int l : {1,2,3,4,5,6,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,
                          255,256,257,511,512,513,1023,1024,1025,2045,2046,2047,2048})
                for (int c : {l, l + (l%2 ? 2 : 1)})
                    cases.push_back({1,l,c,"random",h});
        }
        for (auto mode : {"rescale","reverse"})
            for (int l : {5,33}) cases.push_back({1,l,64,mode});
        for (auto mode : {"mean","constant","heads","first","middle","last","equal","negative"})
            cases.push_back({1,65,79,mode});
        cases.push_back({1,33,64,"hand"});
        return cases;
    }
}

int main(int argc, char** argv) {
    try {
        const bool small = argc == 2 && std::string(argv[1]) == "--small";
        if (argc != 1 && !small) throw std::invalid_argument("Expected optional --small");
        invalid_cases(paths[1]);
        invalid_cases(paths[2]);
        cudaStream_t side;
        CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        std::mt19937 rng(SEED);
        std::cout << "seed=" << SEED << '\n';
        int tests = 0, failures = 0;
        for (const auto& a : matrix(small)) {
            Inputs x(a, rng);
            const auto ref = reference(a, x);
            check_reference(a, ref);
            std::array<Floats,3> previous;
            for (float poison : {-10000.f, 10000.f}) {
                if (a.c == a.l && poison > 0) continue;
                x.poison(a, poison);
                for (auto stream : {cudaStream_t{}, side}) {
                    auto check = [&](const char* name, const Floats& y, const Doubles& expected) {
                        std::cout << name << " mode=" << a.mode << " H=" << a.heads << " L=" << a.l
                                  << " C=" << a.c << " poison=" << poison
                                  << " stream=" << (stream ? "side" : "default");
                        failures += !compare(y, expected);
                        ++tests;
                    };
                    constexpr const char* names[] = {"B-ref","V1-ref","V2-ref"};
                    for (int i = 0; i < 3; ++i) {
                        auto y = run_gpu(a, x, stream, paths[i]);
                        check(names[i], y, ref);
                        if (!previous[i].empty() && previous[i] != y)
                            throw std::runtime_error("Tail or stream affected output");
                        previous[i] = std::move(y);
                    }
                    auto pair = [&](const char* name, int i, int j) {
                        check(name, previous[i], Doubles(previous[j].begin(), previous[j].end()));
                    };
                    pair("V1-V2",1,2);
                    pair("V1-B",1,0);
                    pair("V2-B",2,0);
                }
            }
        }
        CUDA_CHECK(cudaStreamDestroy(side));
        std::cout << "comparisons=" << tests << " failures=" << failures << '\n';
        return failures != 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
