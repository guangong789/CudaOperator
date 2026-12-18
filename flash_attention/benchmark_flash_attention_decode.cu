#include "cached_test_utils.cuh"
#include <flash_attention_decode_api.cuh>
#include <chrono>

namespace {
    constexpr int iterations = 32, repeats = 24, capacity = 2048;
    constexpr const char* names[] = {"B", "V1", "V2"};

    // Inspect the actual captured launches without exposing private kernel symbols.
    void inspect(cudaGraph_t graph, int path) {
        cudaGraphNode_t nodes[iterations];
        size_t count = iterations;
        CUDA_CHECK(cudaGraphGetNodes(graph, nodes, &count));
        if (count != iterations) throw std::runtime_error("Unexpected graph size");
        cudaKernelNodeParams p{};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(nodes[0], &p));
        int blocks;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, p.func, p.blockDim.x, p.sharedMemBytes));
        std::cerr << names[path] << " threads=" << p.blockDim.x
                  << " dynamic=" << p.sharedMemBytes << " blocks/SM=" << blocks << '\n';
    }

    void measure(int heads, int length, cudaStream_t stream, std::mt19937& rng) {
        Case a{1,length,capacity,"random",heads};
        Inputs x(a, rng);
        const auto ref = reference(a, x);
        // Use aligned allocations for timing. Offset/canary tests run separately.
        DeviceBuffer q(x.q.size()), k(x.k.size()), v(x.v.size()), o(x.q.size());
        for (auto pair : {std::pair{q.base,&x.q}, std::pair{k.base,&x.k}, std::pair{v.base,&x.v}})
            CUDA_CHECK(cudaMemcpyAsync(pair.first, pair.second->data(), pair.second->size()*sizeof(float),
                                       cudaMemcpyHostToDevice, stream));
        auto launch = [&](int path) {
            if (path == 0)
                launch_flash_attention_cached(q.base,k.base,v.base,o.base,heads,1,length,capacity,stream);
            else {
                auto fn = path == 1 ? launch_flash_attention_decode_v1 : launch_flash_attention_decode_v2;
                fn(q.base,k.base,v.base,o.base,heads,length,capacity,stream);
            }
        };
        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        cudaGraphExec_t exec[3];
        Floats y(ref.size());
        for (int path = 0; path < 3; ++path) {
            launch(path);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int j = 0; j < iterations; ++j) launch(path);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            if (heads == 4 && length == 1) inspect(graph, path);
            CUDA_CHECK(cudaGraphInstantiate(&exec[path], graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaMemsetAsync(o.base, 0xff, y.size()*sizeof(float), stream));
            CUDA_CHECK(cudaGraphLaunch(exec[path], stream));
            CUDA_CHECK(cudaMemcpyAsync(y.data(), o.base, y.size()*sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < y.size(); ++i)
                if (!std::isfinite(y[i]) || std::abs(y[i]-ref[i]) > ATOL+RTOL*std::abs(ref[i]))
                    throw std::runtime_error("Graph output failed FP64 check");
        }

        // All six permutations, repeated four times. One graph submits 32 serial kernels.
        constexpr int order[][3] = {{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
        for (int r = 0; r < repeats; ++r) {
            for (int mode : {r%2, 1-r%2}) {
                for (int path : order[r%6]) {
                    CUDA_CHECK(cudaEventRecord(start, stream));
                    const auto t0 = std::chrono::steady_clock::now();
                    if (mode == 0) CUDA_CHECK(cudaGraphLaunch(exec[path], stream));
                    else for (int j = 0; j < iterations; ++j) launch(path);
                    const auto t1 = std::chrono::steady_clock::now();
                    CUDA_CHECK(cudaEventRecord(stop, stream));
                    CUDA_CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                    double us = ms * 1000.0 / iterations;
                    double host = std::chrono::duration<double,std::micro>(t1-t0).count()/iterations;
                    double bytes = 2.0 * heads * length * D * sizeof(float);
                    std::cout << heads << ',' << length << ',' << (mode ? "launcher" : "graph")
                              << ',' << names[path] << ',' << r << ',' << us << ',' << host << ','
                              << bytes/(us*1000) << '\n';
                }
            }
        }
        for (auto e : exec) CUDA_CHECK(cudaGraphExecDestroy(e));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }
}

int main() {
    try {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
        std::cerr << p.name << " SM" << p.major << p.minor << " SMs=" << p.multiProcessorCount
                  << " warps/SM=" << p.maxThreadsPerMultiProcessor/p.warpSize
                  << " blocks/SM=" << p.maxBlocksPerMultiProcessor
                  << " regs/SM=" << p.regsPerMultiprocessor
                  << " shared/SM=" << p.sharedMemPerMultiprocessor
                  << " L2=" << p.l2CacheSize << " seed=" << SEED << " capacity=" << capacity
                  << " warmup=" << iterations+1 << " iterations=" << iterations
                  << " repeats=" << repeats << '\n';
        std::mt19937 rng(SEED);
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        std::cout << std::setprecision(10) << "H,L,mode,path,repeat,event_us,host_us,kv_GBs\n";
        for (int l : {1,16,32,64,128,256,512,1024,2048}) measure(4,l,stream,rng);
        for (int h : {8,16,32,64})
            for (int l : {256,1024,2048}) measure(h,l,stream,rng);
        CUDA_CHECK(cudaStreamDestroy(stream));
        std::cerr << "All graph outputs passed FP64 checks\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
