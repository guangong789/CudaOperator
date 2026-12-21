#include "cached_test_utils.cuh"
#include <chrono>
#include <flash_attention_splitkv_api.cuh>
#include <fstream>

namespace {
constexpr int capacity = 2048, iterations = 32, repeats = 32;

// B=1, H=4, D=64. Files store raw FP32 Q[H,1,D], then full K,V[H,capacity,D].
// Modes 0/1/2 measure synchronized wall, single Event and batch Event per call.
template <typename Handle, auto destroy> struct Owner {
  Handle handle{};
  Owner() = default;
  Owner(const Owner &) = delete;
  Owner &operator=(const Owner &) = delete;
  ~Owner() {
    if (handle)
      destroy(handle);
  }
  void close() {
    auto h = handle;
    handle = nullptr;
    CUDA_CHECK(destroy(h));
  }
};

struct Plan {
  int splits;
  float *ws;
  size_t bytes;
};

void measure(int length, cudaStream_t stream, std::mt19937 &rng) {
  Case a{1, length, capacity, "random", H};
  Inputs x(a, rng);
  const auto ref = reference(a, x);
  DeviceBuffer q(x.q.size()), k(x.k.size()), v(x.v.size()), o(x.q.size());
  auto upload = [&](DeviceBuffer &buf, const Floats &src) {
    CUDA_CHECK(cudaMemcpyAsync(buf.base, src.data(), src.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
  };
  upload(q, x.q);
  upload(k, x.k);
  upload(v, x.v);

  std::ofstream raw(std::to_string(length) + ".bin", std::ios::binary);
  raw.exceptions(std::ios::badbit | std::ios::failbit);
  for (auto t : {&x.q, &x.k, &x.v})
    raw.write(reinterpret_cast<const char *>(t->data()),
              t->size() * sizeof(float));
  raw.close();
  auto bytes = flash_attention_splitkv_workspace_bytes(H, 32);
  DeviceBuffer scratch(bytes / sizeof(float));
  Plan plans[] = {{1, nullptr, 0}, {32, scratch.base, bytes}};
  auto launch = [&](const Plan &p) {
    launch_flash_attention_splitkv(q.base, k.base, v.base, o.base, p.ws,
                                   p.bytes, H, length, capacity, p.splits,
                                   stream);
  };
  Owner<cudaEvent_t, cudaEventDestroy> first, last;
  auto &start = first.handle;
  auto &stop = last.handle;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  for (auto p : plans) {
    CUDA_CHECK(
        cudaMemsetAsync(o.base, 0xff, ref.size() * sizeof(float), stream));
    for (int i = 0; i < 33; ++i)
      launch(p);
    Floats y(ref.size());
    CUDA_CHECK(cudaMemcpyAsync(y.data(), o.base, y.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < y.size(); ++i)
      if (!std::isfinite(y[i]) ||
          std::abs(y[i] - ref[i]) > ATOL + RTOL * std::abs(ref[i]))
        throw std::runtime_error("FP64 precheck failed");
  }

  for (int r = -2; r < repeats; ++r)
    for (int i = 0; i < 2; ++i) {
      auto p = plans[(i + r + 2) % 2];
      for (int j = 0; j < 3; ++j) {
        int mode = (j + r + 3) % 3;
        int count = mode == 2 ? iterations : 1;
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (mode)
          CUDA_CHECK(cudaEventRecord(start, stream));
        auto t = std::chrono::steady_clock::now();
        for (int k = 0; k < count; ++k)
          launch(p);
        double us;
        if (mode) {
          CUDA_CHECK(cudaEventRecord(stop, stream));
          CUDA_CHECK(cudaEventSynchronize(stop));
          float ms;
          CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
          us = 1000. * ms / count;
        } else {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          us = std::chrono::duration<double, std::micro>(
                   std::chrono::steady_clock::now() - t)
                   .count();
        }
        if (r >= 0)
          std::cout << length << ',' << p.splits << ',' << mode << ',' << r
                    << ',' << us << '\n';
      }
    }
  first.close();
  last.close();
  std::cerr << "L=" << length << " FP64 checks=2 PASS\n";
}
} // namespace

int main() {
  try {
    std::cerr << "H=" << H << " D=" << D << " capacity=" << capacity
              << " seed=" << SEED << " iterations=" << iterations
              << " repeats=" << repeats << " warmup=" << 1 + iterations << '\n';
    std::cout << std::setprecision(10) << "L,S,mode,repeat,us\n";
    Owner<cudaStream_t, cudaStreamDestroy> owner;
    auto &stream = owner.handle;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::mt19937 rng(SEED);
    for (int length : {32, 512, 2048})
      measure(length, stream, rng);
    owner.close();
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
}
