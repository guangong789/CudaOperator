#include "cached_test_utils.cuh"
#include <flash_attention_decode_api.cuh>
#include <flash_attention_splitkv_api.cuh>
#include <array>
#include <climits>

namespace {
    using Buffer = DeviceBuffer;
    std::mt19937 rng(SEED);

    void require(bool ok, const char* what) {
        if (!ok) throw std::runtime_error(what);
    }

    struct Metric {
        const char* name;
        size_t checks = 0;
        double worst = 0;
        void check(double value, double ref, double limit) {
            const double error = std::abs(value - ref);
            if (!(error <= limit)) {
                std::cerr << name << " actual=" << value << " expected=" << ref
                          << " abs=" << error << " limit=" << limit << '\n';
                throw std::runtime_error("numerical mismatch");
            }
            ++checks;
            worst = std::max(worst, error);
        }
        template<class Values>
        void output(const Floats& y, const Values& ref) {
            require(y.size() == ref.size(), "output shape");
            for (size_t i = 0; i < y.size(); ++i)
                check(y[i], ref[i], ATOL + RTOL * std::abs(double(ref[i])));
        }
        void report() const {
            std::cout << name << " elements=" << checks << " max_abs=" << worst << '\n';
        }
    };
    Metric peak{"m"}, normalizer{"l"}, acc{"A"}, merged{"merge-only"}, full{"FP64"},
           v1{"C1-V1"}, v2{"C1-V2"}, cached{"cached"}, reused{"reuse"};
    int empty = 0, nonempty = 0, runs = 0;

    void invalid() {
        Buffer pool(4096);
        auto p = pool.data();
        const size_t size = 2 * 66 * sizeof(float);
        int count = 0;
        auto reject = [&](int h, int l, int c, int s, size_t bytes, int null = -1,
                          int dest = -1, int src = 0, int offset = 0) {
            float* a[] = {p,p+256,p+512,p+768,p+1024};
            if (null >= 0) a[null] = nullptr;
            if (dest >= 0) a[dest] = reinterpret_cast<float*>(
                reinterpret_cast<char*>(a[src]) + offset);
            try {
                launch_flash_attention_splitkv(a[0],a[1],a[2],a[3],a[4],bytes,h,l,c,s,nullptr);
            } catch (const std::invalid_argument&) {
                ++count;
                return;
            }
            throw std::runtime_error("invalid launch accepted");
        };
        for (int i = 0; i < 5; ++i) {
            reject(1,1,1,2,size,i);
            reject(1,1,1,2,size,-1,i,i,1);
        }
        for (int i = 0; i < 4; ++i) {
            reject(1,1,1,2,size,-1,4,i,4);
            if (i < 3) reject(1,1,1,2,size,-1,3,i,4);
        }
        reject(0,1,1,2,size);
        reject(1,0,1,2,size);
        reject(1,2,1,2,size);
        reject(1,1,0,2,size);
        reject(1,1,1,0,size);
        reject(1,1,1,33,size);
        reject(1,1,1,2,size-1);
        reject(65536,1,1,2,size*65536);
        reject(INT_MAX,1,INT_MAX,1,0);
        for (int s = 1; s <= 32; ++s)
            require(flash_attention_splitkv_workspace_bytes(H,s) ==
                    (s == 1 ? 0 : H*s*66*sizeof(float)), "workspace query");
        std::cout << "rejections=" << count << '\n';
    }

    // Derive boundaries independently by carrying the remainder of L/S.
    std::vector<int> boundaries(int l, int s) {
        std::vector<int> edges{0};
        int rem = 0;
        for (int i = 0; i < s; ++i) {
            rem += l % s;
            int n = l/s + (rem >= s);
            rem %= s;
            edges.push_back(edges.back() + n);
            require(edges.back() == int(size_t(i+1)*l/s), "partition discontinuity");
        }
        require(edges.back() == l, "incomplete partition");
        return edges;
    }

    void states(const Case& a, int s, const Inputs& x, const Floats& w) {
        const auto edge = boundaries(a.l,s);
        for (int h = 0; h < a.heads; ++h) {
            for (int i = 0; i < s; ++i) {
                int id = h*s+i, stats = a.heads*s*D + id*2;
                const int start = edge[i], n = edge[i+1]-start;
                if (!n) {
                    ++empty;
                    require(w[stats] == -INFINITY && w[stats+1] == 0, "empty stats");
                    for (int d = 0; d < D; ++d) require(w[id*D+d] == 0, "empty A");
                    continue;
                }
                ++nonempty;
                Doubles scores(n), sums(D), magnitudes(D);
                for (int j = 0; j < n; ++j)
                    for (int d = 0; d < D; ++d)
                        scores[j] += double(x.q[h*D+d])*x.k[(h*a.c+start+j)*D+d]/8;
                double m = *std::max_element(scores.begin(), scores.end()), l = 0;
                for (int j = 0; j < n; ++j) {
                    double weight = std::exp(scores[j]-m);
                    l += weight;
                    for (int d = 0; d < D; ++d) {
                        double term = weight*x.v[(h*a.c+start+j)*D+d];
                        sums[d] += term;
                        magnitudes[d] += std::abs(term);
                    }
                }
                // Absolute dot error scales with sum |q*k|/8 (<=8 for random inputs).
                // Bound accumulation by the L1 mass, even when signed V cancels.
                peak.check(w[stats],m,1e-5);
                normalizer.check(w[stats+1],l,1e-4*l);
                for (int d = 0; d < D; ++d)
                    acc.check(w[id*D+d],sums[d],1e-6 + 1e-4*magnitudes[d]);
            }
        }
    }

    Floats poison(Buffer& b, cudaStream_t stream) {
        Floats data(b.count+2*Buffer::pad,Buffer::guard);
        std::fill_n(data.begin()+Buffer::pad,b.count,NAN);
        CUDA_CHECK(cudaMemcpyAsync(b.base,data.data(),data.size()*sizeof(float),
                                   cudaMemcpyHostToDevice,stream));
        return data;
    }

    Floats read_guarded(const Buffer& b, Floats& data, cudaStream_t stream) {
        CUDA_CHECK(cudaMemcpyAsync(data.data(),b.base,data.size()*sizeof(float),
                                   cudaMemcpyDeviceToHost,stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int i = 0; i < Buffer::pad; ++i)
            require(data[i] == Buffer::guard && data[data.size()-1-i] == Buffer::guard,"canary");
        return Floats(data.begin()+Buffer::pad,data.end()-Buffer::pad);
    }

    void exercise(Case a, int s, cudaStream_t stream) {
        std::cout << a.mode << " H=" << a.heads << " L=" << a.l << " C=" << a.c
                  << " S=" << s << " side=" << bool(stream) << std::endl;
        Inputs x(a,rng);
        if (a.mode == "uneven") {
            std::fill(x.q.begin(),x.q.end(),0);
            std::fill(x.k.begin(),x.k.end(),0);
            for (int h = 0; h < a.heads; ++h)
                for (int j = 0; j < 5; ++j)
                    std::fill_n(x.v.data()+(h*a.c+j)*D,D,j < 2 ? 0.f : 10.f);
        }
        if (a.mode == "boundary") {
            std::fill(x.q.begin(),x.q.end(),0);
            std::fill(x.k.begin(),x.k.end(),0);
            for (int h = 0; h < a.heads; ++h) {
                x.q[h*D] = 8;
                x.k[(h*a.c+a.l/s-1)*D] = 6;
                x.k[(h*a.c+a.l/s)*D] = 7;
                std::fill_n(x.v.data()+(h*a.c+a.l/s)*D,D,3.f);
            }
        }
        auto ref = reference(a,x);
        if (a.mode == "uneven") for (double y : ref) require(std::abs(y-6)<1e-12,"uneven mean");
        if (a.mode == "mean") check_reference(a,ref);
        if (a.l == 1)
            for (int h = 0; h < a.heads; ++h)
                for (int d = 0; d < D; ++d) require(ref[h*D+d]==x.v[h*a.c*D+d],"singleton");
        Buffer q(x.q.size()), k(x.k.size()), v(x.v.size()), o(x.q.size());
        size_t bytes = flash_attention_splitkv_workspace_bytes(a.heads,s);
        Buffer w(bytes/sizeof(float));
        Floats previous;
        for (float tail : {-10000.f,10000.f}) {
            if (tail > 0 && a.l == a.c) continue;
            x.poison(a,tail);
            q.upload(x.q,stream);
            k.upload(x.k,stream);
            v.upload(x.v,stream);
            auto wg = poison(w,stream), og = poison(o,stream);
            launch_flash_attention_splitkv(q.data(),k.data(),v.data(),o.data(),
                bytes ? w.data() : nullptr,bytes,a.heads,a.l,a.c,s,stream);
            auto y = read_guarded(o,og,stream);
            auto state = read_guarded(w,wg,stream);
            if (s > 1) states(a,s,x,state);
            q.unchanged(x.q);
            k.unchanged(x.k);
            v.unchanged(x.v);
            full.output(y,ref);
            if (!previous.empty()) require(previous == y,"invalid tail affected result");
            previous = y;
            v1.output(y,run_gpu(a,x,stream,launch_flash_attention_decode_v1));
            auto tiled = run_gpu(a,x,stream,launch_flash_attention_decode_v2);
            v2.output(y,tiled);
            if (s == 1) require(y == tiled,"S=1 differs from C1-V2");
            cached.output(y,run_gpu(a,x,stream));
            ++runs;
        }
    }

    void merge_only(cudaStream_t stream) {
        // Each synthetic partition consists of l equal scores m and constant V.
        for (std::string mode : {"equal","first","last","tiny","empty","one","ln2","reverse"}) {
            const bool hand = mode == "ln2" || mode == "reverse";
            const int s = hand ? 2 : 7;
            Floats data(s*66);
            Doubles ref(D);
            double total = 0;
            for (int i = 0; i < s; ++i) {
                float m = 0, l = hand ? 2-i : 1+i;
                if ((mode == "empty" && i%2) || (mode == "one" && i != 5)) {
                    data[s*D+2*i] = -INFINITY;
                    continue;
                }
                if (mode == "first" && i == 0) m = 100;
                if (mode == "last" && i == s-1) m = 100;
                if (mode == "tiny" && i == 2) m = -70;
                if (hand && i == 1) m = std::log(2.f);
                data[s*D+2*i] = m;
                data[s*D+2*i+1] = l;
                total += std::exp(double(m))*l;
                for (int d = 0; d < D; ++d) {
                    float value = hand ? (mode == "ln2" ? 2*i : 2-2*i) : i-d/32.f;
                    if (mode == "tiny" && i == 2) value = 1e31f;
                    data[i*D+d] = l*value;
                    ref[d] += std::exp(double(m))*data[i*D+d];
                }
            }
            for (double& y : ref) y /= total;
            Buffer w(data.size()), o(D);
            w.upload(data,stream);
            auto guard = poison(o,stream);
            splitkv::launch_merge(w.data(),data.size()*sizeof(float),o.data(),1,s,stream);
            auto y = read_guarded(o,guard,stream);
            w.unchanged(data);
            merged.output(y,ref);
            if (hand) merged.output(y,Doubles(D,1));
            std::cout << "merge " << mode << " PASS\n";
        }
    }

    void reuse(cudaStream_t stream) {
        Case a{1,33,41,"random",4}, b{1,5,9,"random",8};
        Inputs x(a,rng), y(b,rng);
        Buffer q(x.q.size()), k(x.k.size()), v(x.v.size()), r(y.q.size()), t(y.k.size()), u(y.v.size());
        Buffer first(x.q.size()), second(y.q.size()), third(x.q.size()), w(8*17*66);
        q.upload(x.q,stream);
        k.upload(x.k,stream);
        v.upload(x.v,stream);
        r.upload(y.q,stream);
        t.upload(y.k,stream);
        u.upload(y.v,stream);
        auto guard = poison(w,stream);
        auto submit = [&](Case c, Buffer& q, Buffer& k, Buffer& v, Buffer& o, int s) {
            launch_flash_attention_splitkv(q.data(),k.data(),v.data(),o.data(),w.data(),
                w.count*sizeof(float),c.heads,c.l,c.c,s,stream);
        };
        submit(a,q,k,v,first,7);
        submit(b,r,t,u,second,17);
        submit(a,q,k,v,third,7);
        read_guarded(w,guard,stream);
        auto read = [](Buffer& o) {
            Floats z(o.count);
            CUDA_CHECK(cudaMemcpy(z.data(),o.data(),z.size()*sizeof(float),cudaMemcpyDeviceToHost));
            return z;
        };
        auto z = read(first);
        reused.output(z,reference(a,x));
        reused.output(read(second),reference(b,y));
        require(z == read(third),"workspace reuse");
        std::cout << "A-B-A side=" << bool(stream) << " PASS\n";
    }
}

int main(int argc, char** argv) {
    try {
        const bool small = argc == 2 && std::string(argv[1]) == "--small";
        require(small || argc == 1, "expected optional --small");
        std::cout << "seed=" << SEED << '\n';
        invalid();
        cudaStream_t side;
        CUDA_CHECK(cudaStreamCreateWithFlags(&side,cudaStreamNonBlocking));
        for (int l = 1; l <= 2048; ++l)
            for (int s = 1; s <= 32; ++s) boundaries(l,s);
        merge_only(side);
        for (auto stream : {cudaStream_t{},side}) {
            reuse(stream);
            exercise({1,1,7,"random"},32,stream);
            exercise({1,5,9,"uneven"},2,stream);
            exercise({1,17,19,"mean"},5,stream);
            exercise({1,31,31,"boundary"},3,stream);
            exercise({1,33,37,"random"},7,stream);
            exercise({1,16,16,"random"},1,stream);
        }
        // Cross every requested length and split, rotating heads, padding and stream.
        int index = 0;
        constexpr int heads[] = {1,4,8};
        if (!small) {
            for (int l : {1,2,3,4,5,7,8,9,15,16,17,31,32,33,63,64,65,127,128,129,
                          255,256,257,511,512,513,1023,1024,1025,2047,2048}) {
                int col = 0;
                for (int s : {1,2,3,4,5,7,8,15,16,17,31,32}) {
                    const int n = index+col++;
                    int c = n%2 ? l + 1 + l%2 : l;
                    exercise({1,l,c,"random",heads[n%3]},s,n%4 < 2 ? side : nullptr);
                }
                ++index;
            }
        }
        CUDA_CHECK(cudaStreamDestroy(side));
        for (auto metric : {peak,normalizer,acc,merged,full,v1,v2,cached,reused}) metric.report();
        std::cout << "boundaries=65536 nonempty=" << nonempty << " empty=" << empty
                  << " full_runs=" << runs << " PASS\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
