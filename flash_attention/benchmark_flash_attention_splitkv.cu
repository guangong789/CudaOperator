#include "cached_test_utils.cuh"
#include <flash_attention_splitkv_api.cuh>
#include <chrono>
#include <memory>

namespace {
    constexpr int capacity = 2048, iterations = 32, repeats = 32;
    enum Path { C1, Partial, Merge, Complete };
    constexpr const char* names[] = {"C1-V2","partial","merge","complete"};

    struct Plan {
        Path path;
        int splits;
        float* ws;
        size_t bytes;
        cudaGraphExec_t exec = nullptr;
    };

    void inspect(cudaGraph_t graph, const Plan& plan, bool report) {
        size_t count = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph,nullptr,&count));
        const size_t expected = iterations * (plan.path == Complete ? 2 : 1);
        if (count != expected) throw std::runtime_error("Unexpected graph size");
        if (!report) return;
        std::vector<cudaGraphNode_t> nodes(count);
        CUDA_CHECK(cudaGraphGetNodes(graph,nodes.data(),&count));
        std::cerr << names[plan.path] << " nodes=" << count;
        if (plan.path != Complete) {
            cudaKernelNodeParams p{};
            CUDA_CHECK(cudaGraphKernelNodeGetParams(nodes.front(),&p));
            int blocks;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks,p.func,p.blockDim.x,p.sharedMemBytes));
            std::cerr << " grid=" << p.gridDim.x << 'x' << p.gridDim.y
                      << " threads=" << p.blockDim.x << " dynamic=" << p.sharedMemBytes
                      << " blocks/SM=" << blocks;
        }
        std::cerr << '\n';
    }

    void measure(int length, cudaStream_t stream, std::mt19937& rng) {
        Case a{1,length,capacity,"random",H};
        Inputs x(a,rng);
        const auto ref = reference(a,x);
        DeviceBuffer q(x.q.size()), k(x.k.size()), v(x.v.size()), o(x.q.size());
        auto upload = [&](DeviceBuffer& buf, const Floats& src) {
            CUDA_CHECK(cudaMemcpyAsync(buf.base,src.data(),src.size()*sizeof(float),
                                       cudaMemcpyHostToDevice,stream));
        };
        upload(q,x.q);
        upload(k,x.k);
        upload(v,x.v);

        // One persistent workspace per split count. All writers use the same Q/K/V,
        // so interleaved merge-only runs always consume the correct partial state.
        std::vector<std::unique_ptr<DeviceBuffer>> work;
        std::vector<Plan> plans{{C1,1,nullptr,0}};
        for (int s : {2,4,8,16,32}) {
            size_t bytes = flash_attention_splitkv_workspace_bytes(H,s);
            work.push_back(std::make_unique<DeviceBuffer>(bytes/sizeof(float)));
            for (auto path : {Partial,Merge,Complete})
                plans.push_back({path,s,work.back()->base,bytes});
        }
        auto launch = [&](const Plan& p) {
            if (p.path == Partial)
                splitkv::launch_partial(q.base,k.base,v.base,p.ws,p.bytes,H,length,capacity,p.splits,stream);
            else if (p.path == Merge)
                splitkv::launch_merge(p.ws,p.bytes,o.base,H,p.splits,stream);
            else
                launch_flash_attention_splitkv(q.base,k.base,v.base,o.base,p.ws,p.bytes,
                                                H,length,capacity,p.splits,stream);
        };
        cudaEvent_t start,stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
        for (auto& p : plans) {
            // Partial precedes Merge in setup. Check both paths outside timing.
            launch(p);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaGraph_t graph;
            CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
            for (int j = 0; j < iterations; ++j) launch(p);
            CUDA_CHECK(cudaStreamEndCapture(stream,&graph));
            inspect(graph,p,length == 1 && p.splits <= 2);
            CUDA_CHECK(cudaGraphInstantiate(&p.exec,graph,0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaMemsetAsync(o.base,0xff,ref.size()*sizeof(float),stream));
            CUDA_CHECK(cudaGraphLaunch(p.exec,stream));
            if (p.path == Partial)
                splitkv::launch_merge(p.ws,p.bytes,o.base,H,p.splits,stream);
            Floats y(ref.size());
            CUDA_CHECK(cudaMemcpyAsync(y.data(),o.base,y.size()*sizeof(float),
                                       cudaMemcpyDeviceToHost,stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            for (size_t i = 0; i < y.size(); ++i)
                if (!std::isfinite(y[i]) || std::abs(y[i]-ref[i]) > ATOL+RTOL*std::abs(ref[i]))
                    throw std::runtime_error("FP64 precheck failed");
        }

        // Rotate through all 16 positions, then reverse. Alternate timing modes.
        const int n = int(plans.size());
        for (int r = 0; r < repeats; ++r) {
            for (int mode : {r%2,1-r%2}) {
                for (int i = 0; i < n; ++i) {
                    const Plan& p = plans[(5*r + (r < n ? i : n-1-i)) % n];
                    CUDA_CHECK(cudaEventRecord(start,stream));
                    auto t0 = std::chrono::steady_clock::now();
                    if (mode == 0) CUDA_CHECK(cudaGraphLaunch(p.exec,stream));
                    else for (int j = 0; j < iterations; ++j) launch(p);
                    auto t1 = std::chrono::steady_clock::now();
                    CUDA_CHECK(cudaEventRecord(stop,stream));
                    CUDA_CHECK(cudaEventSynchronize(stop));
                    float ms;
                    CUDA_CHECK(cudaEventElapsedTime(&ms,start,stop));
                    double host = std::chrono::duration<double,std::micro>(t1-t0).count()/iterations;
                    std::cout << length << ',' << p.splits << ',' << names[p.path] << ','
                              << (mode ? "launcher" : "graph") << ',' << r << ',' << i << ','
                              << ms*1000.0/iterations << ',' << host << ',' << p.bytes << '\n';
                }
            }
        }
        for (auto& p : plans) CUDA_CHECK(cudaGraphExecDestroy(p.exec));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        std::cerr << "L=" << length << " FP64 checks=16 PASS\n";
    }
}

int main() {
    try {
        std::cerr << "H=" << H << " D=" << D << " capacity=" << capacity << " seed=" << SEED
                  << " iterations=" << iterations << " repeats=" << repeats
                  << " warmup=" << 1+iterations << '\n';
        std::cout << std::setprecision(10)
                  << "L,S,path,mode,repeat,position,event_us,host_us,workspace_bytes\n";
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        std::mt19937 rng(SEED);
        for (int length : {1,16,32,64,128,256,512,1024,2048,1280,1408,1472,1536,1600,1664,1792})
            measure(length,stream,rng);
        CUDA_CHECK(cudaStreamDestroy(stream));
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
