#pragma once

#include <flash_attention_cached_api.cuh>
#include <cudaHelper/cuda_check.cuh>

#include <algorithm>
#include <iomanip>
#include <stdexcept>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {
    constexpr int D = 64, H = 4, SEED = 2026;
    constexpr double ATOL = 1e-5, RTOL = 1e-4;
    using Floats = std::vector<float>;
    using Doubles = std::vector<double>;

    struct Case {
        int t, l, c;
        std::string mode;
        int heads = H;
    };

    struct Inputs {
        Floats q, k, v;
        Inputs(const Case& a, std::mt19937& rng)
            : q(a.heads*a.t*D), k(a.heads*a.c*D), v(k.size()) {
            std::uniform_real_distribution<float> random(-1, 1);
            for (auto* x : {&q, &k, &v})
                for (float& f : *x) f = random(rng);
            if (a.mode == "random") return;
            if (a.mode == "constant" || a.mode == "heads") {
                for (int h = 0; h < a.heads; ++h)
                    std::fill_n(v.data()+h*a.c*D, a.c*D, a.mode == "heads" ? h+1.f : 2.f);
                return;
            }
            std::fill(q.begin(), q.end(), 0);
            std::fill(k.begin(), k.end(), 0);
            std::fill(v.begin(), v.end(), 0);
            for (int h = 0; h < a.heads; ++h) {
                int last = (h*a.c+a.l-1)*D;
                if (a.mode == "mean") {
                    for (int j = 0; j < a.l; ++j)
                        std::fill_n(v.data()+(h*a.c+j)*D, D, float(j));
                } else if (a.mode == "hand") {
                    std::fill_n(v.data()+last, D, 33.f);
                } else {
                    for (int i = 0; i < a.t; ++i) q[(h*a.t+i)*D] = 8;
                    // Q[0] = 8 cancels the D64 scale, so K[0] sets each score.
                    const int base = h*a.c*D;
                    if (a.mode == "rescale" || a.mode == "reverse") {
                        k[last] = std::log(float(a.l-1));
                        if (a.mode == "reverse") std::fill_n(v.data()+base, (a.l-1)*D, 2.f);
                        else std::fill_n(v.data()+last, D, 2.f);
                    } else if (a.mode == "last") {
                        k[last] = 100;
                        std::fill_n(v.data()+last, D, 1.f);
                    } else {
                        // Distinct values make the winning tile observable.
                        for (int j = 0; j < a.l; ++j) {
                            std::fill_n(v.data()+base+j*D, D, float(1+j/32));
                            if (a.mode == "negative") k[base+j*D] = -1000;
                        }
                        if (a.mode == "first") k[base] = 100;
                        if (a.mode == "middle") k[base+32*D] = 100;
                    }
                }
            }
        }

        void poison(const Case& a, float value) {
            for (int h = 0; h < a.heads; ++h) {
                int tail = (h*a.c+a.l)*D;
                std::fill_n(k.data()+tail, (a.c-a.l)*D, value);
                std::fill_n(v.data()+tail, (a.c-a.l)*D, -value);
            }
        }
    };

    Doubles reference(const Case& a, const Inputs& x) {
        Doubles out(x.q.size());
        for (int h = 0; h < a.heads; ++h) {
            for (int i = 0; i < a.t; ++i) {
                const int visible = a.l - a.t + i + 1;
                const int row = (h*a.t+i)*D;
                Doubles scores(visible);
                for (int j = 0; j < visible; ++j) {
                    double dot = 0;
                    for (int d = 0; d < D; ++d)
                        dot += double(x.q[row+d]) * x.k[(h*a.c+j)*D+d];
                    scores[j] = dot / std::sqrt(double(D));
                }
                double peak = *std::max_element(scores.begin(), scores.end());
                double sum = 0;
                for (double& score : scores) sum += (score = std::exp(score-peak));
                for (int j = 0; j < visible; ++j)
                    for (int d = 0; d < D; ++d)
                        out[row+d] += (scores[j]/sum) * x.v[(h*a.c+j)*D+d];
            }
        }
        return out;
    }

    void check_reference(const Case& a, const Doubles& out) {
        for (int h = 0; h < a.heads; ++h)
            for (int i = 0; i < a.t; ++i) {
                int pos = a.l-a.t+i;
                double expected = 1; // hand
                // Account for the rounded FP32 score in the mathematical oracle.
                if (a.mode == "rescale" || a.mode == "reverse") {
                    const double w = std::exp(double(std::log(float(a.l-1))));
                    expected = 2*(a.mode == "reverse" ? a.l-1 : w)/(a.l-1+w);
                }
                if (a.mode == "middle") expected = 2;
                if (a.mode == "equal" || a.mode == "negative") expected = 99.0/65;
                if (a.mode == "mean") expected = pos/2.0;
                if (a.mode == "heads") expected = h+1;
                if (a.mode == "constant") expected = 2;
                if (a.mode == "last") expected = pos == a.l-1 ? 1/(1+pos*std::exp(-100.0)) : 0;
                for (int d = 0; d < D; ++d) {
                    double y = out[(h*a.t+i)*D+d];
                    if (!std::isfinite(y) || (a.mode == "random" ? std::abs(y) > 1.000000000001
                                                                : std::abs(y-expected) > 1e-12))
                        throw std::runtime_error("FP64 reference invariant failed");
                }
            }
    }

    struct DeviceBuffer {
        static constexpr int pad = 33; // Deliberately nonzero, not float4 aligned.
        static constexpr float guard = -123456.f;
        float* base = nullptr;
        size_t count;
        explicit DeviceBuffer(size_t n) : count(n) {
            CUDA_CHECK(cudaMalloc(&base, (count+2*pad)*sizeof(float)));
        }
        DeviceBuffer(const DeviceBuffer&) = delete;
        ~DeviceBuffer() { cudaFree(base); }
        float* data() const { return base + pad; }

        void upload(const Floats& src, cudaStream_t stream) {
            CUDA_CHECK(cudaMemcpyAsync(data(), src.data(), count*sizeof(float),
                                    cudaMemcpyHostToDevice, stream));
        }
        void unchanged(const Floats& src) const {
            Floats copy(count);
            CUDA_CHECK(cudaMemcpy(copy.data(), data(), count*sizeof(float), cudaMemcpyDeviceToHost));
            if (copy != src) throw std::runtime_error("Input storage modified");
        }
    };

    using DecodeLauncher = void (*)(const float*, const float*, const float*, float*,
                                    int, int, int, cudaStream_t);

    Floats run_gpu(const Case& a, const Inputs& x, cudaStream_t stream,
                   DecodeLauncher decode = nullptr) {
        using B = DeviceBuffer;
        B q(x.q.size()), k(x.k.size()), v(x.v.size()), o(x.q.size());
        Floats guarded(o.count+2*B::pad, B::guard);
        std::fill_n(guarded.begin()+B::pad, o.count, std::numeric_limits<float>::quiet_NaN());
        q.upload(x.q, stream);
        k.upload(x.k, stream);
        v.upload(x.v, stream);
        CUDA_CHECK(cudaMemcpyAsync(o.base, guarded.data(), guarded.size()*sizeof(float),
                                cudaMemcpyHostToDevice, stream));
        if (decode)
            decode(q.data(), k.data(), v.data(), o.data(), a.heads, a.l, a.c, stream);
        else
            launch_flash_attention_cached(q.data(), k.data(), v.data(), o.data(), a.heads, a.t, a.l, a.c, stream);
        CUDA_CHECK(cudaMemcpyAsync(guarded.data(), o.base, guarded.size()*sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        q.unchanged(x.q);
        k.unchanged(x.k);
        v.unchanged(x.v);
        for (int i = 0; i < B::pad; ++i)
            if (guarded[i] != B::guard || guarded[guarded.size()-1-i] != B::guard)
                throw std::runtime_error("Output canary corrupted");
        return Floats(guarded.begin()+B::pad, guarded.end()-B::pad);
    }

    bool compare(const Floats& actual, const Doubles& ref) {
        double max_abs = 0, max_rel = 0, sum_abs = 0;
        size_t nan = 0, inf = 0, violations = 0, worst = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double y = actual[i], r = std::abs(ref[i]);
            if (!std::isfinite(y)) {
                nan += std::isnan(y);
                inf += std::isinf(y);
                ++violations;
                worst = i;
                continue;
            }
            double err = std::abs(y-ref[i]);
            sum_abs += err;
            if (err > max_abs) { max_abs = err; worst = i; }
            max_rel = std::max(max_rel, err/std::max(r, 1e-12));
            violations += err > ATOL+RTOL*r;
        }
        std::cout << std::setprecision(12) << " max_abs=" << max_abs
                  << " mean_abs=" << sum_abs/ref.size() << " max_rel=" << max_rel
                  << " worst=" << worst << " nan=" << nan
                << " inf=" << inf << " violations=" << violations;
        if (violations) std::cout << " index=" << worst << " actual=" << actual[worst]
                                << " ref=" << ref[worst];
        std::cout << '\n';
        return violations == 0;
    }
}
