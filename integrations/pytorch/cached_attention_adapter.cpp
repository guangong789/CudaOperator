#include "cached_attention_adapter.h"
#include "flash_attention_cached_api.cuh"
#include "flash_attention_decode_api.cuh"
#include "flash_attention_splitkv_api.cuh"

#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/variable.h>
#include <limits>

namespace cudaoperator {
namespace {
    using at::Tensor;
    constexpr int64_t max_int = std::numeric_limits<int>::max();

    void check_view(const Tensor& x, const char* name, int rank) {
        TORCH_CHECK(x.defined() && x.is_cuda(), name, " must be CUDA");
        TORCH_CHECK(x.layout() == at::kStrided && x.scalar_type() == at::kFloat,
                    name, " must be strided FP32");
        TORCH_CHECK(x.dim() == rank && x.is_contiguous(), name, " must be contiguous rank ", rank);
        TORCH_CHECK(!x.requires_grad() && !x.is_neg(), name, " must not require grad or be lazy negative");
    }

    // Contiguous view addresses already include storage_offset, including layer slices.
    struct Span {
        uintptr_t begin, end;
        explicit Span(const Tensor& x) : begin(reinterpret_cast<uintptr_t>(x.data_ptr<float>())) {
            TORCH_CHECK(begin && begin % alignof(float) == 0, "Invalid FP32 pointer");
            TORCH_CHECK(uint64_t(x.numel()) <= (UINTPTR_MAX - begin) / sizeof(float),
                        "Tensor address range overflows");
            end = begin + x.numel() * sizeof(float);
        }
        bool overlaps(Span other) const { return begin < other.end && other.begin < end; }
    };

    enum class Path { Prefill, Decode, Split };

    Tensor run(Path path, const Tensor& q, const Tensor& k, const Tensor& v,
               int64_t length, Tensor* ws = nullptr, int64_t splits = 0) {
        check_view(q, "Q", 4);
        check_view(k, "K cache", 4);
        check_view(v, "V cache", 4);
        TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "Device mismatch");
        const auto heads = q.size(1), tokens = q.size(2), capacity = k.size(2);
        TORCH_CHECK(q.size(0) == 1 && q.size(3) == 64 && heads > 0 && heads <= max_int,
                    "Expected Q [1,H,T,64] with positive int H");
        TORCH_CHECK(k.sizes() == v.sizes() && k.size(0) == 1 && k.size(1) == heads && k.size(3) == 64,
                    "Expected matching K/V [1,H,capacity,64]");
        TORCH_CHECK(length > 0 && length <= capacity && capacity <= max_int, "Invalid KV length or capacity");
        TORCH_CHECK(tokens == (path == Path::Prefill ? length : 1), "Invalid query length");
        TORCH_CHECK(path == Path::Decode || heads <= 65535, "Head count exceeds grid.y limit");

        const c10::cuda::CUDAGuard guard(q.device());
        const Span qs(q), ks(k), vs(v);
        TORCH_CHECK(!ks.overlaps(vs), "K and V cache views overlap");
        if (path == Path::Split) {
            TORCH_CHECK(splits >= 2 && splits <= 32, "Expected 2 <= num_splits <= 32");
            check_view(*ws, "Workspace", 1);
            TORCH_CHECK(ws->device() == q.device(), "Workspace device mismatch");
            const auto required = flash_attention_splitkv_workspace_bytes(int(heads), int(splits));
            TORCH_CHECK(uint64_t(ws->numel()) >= required / sizeof(float), "Insufficient workspace view");
            // Even disjoint views can share a version counter. Keep scratch storage
            // independent; K and V may still be disjoint views of one cache.
            TORCH_CHECK(!ws->is_alias_of(q) && !ws->is_alias_of(k) && !ws->is_alias_of(v),
                        "Workspace must have independent storage");
            const Span scratch(*ws);
            TORCH_CHECK(!scratch.overlaps(qs) && !scratch.overlaps(ks) && !scratch.overlaps(vs),
                        "Workspace overlaps an input");
        }

        Tensor out = at::empty(q.sizes(), q.options());
        const auto stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();
        const float *query = q.data_ptr<float>(), *keys = k.data_ptr<float>(), *values = v.data_ptr<float>();
        float* dst = out.data_ptr<float>();
        const int h = int(heads), l = int(length), c = int(capacity);
        if (path == Path::Prefill) {
            launch_flash_attention_cached(query, keys, values, dst, h, l, l, c, stream);
        } else if (path == Path::Decode) {
            launch_flash_attention_decode_v2(query, keys, values, dst, h, l, c, stream);
        } else {
            // The raw CUDA write bypasses ATen in-place ops. Bump exactly once,
            // also rejecting inference tensors outside inference mode before launch.
            torch::autograd::impl::bump_version(*ws);
            launch_flash_attention_splitkv(query, keys, values, dst, ws->data_ptr<float>(),
                                           ws->nbytes(), h, l, c, int(splits), stream);
        }
        return out;
    }
}

at::Tensor cached_prefill(const Tensor& q, const Tensor& k, const Tensor& v, int64_t kv_len) {
    return run(Path::Prefill, q, k, v, kv_len);
}

at::Tensor cached_decode(const Tensor& q, const Tensor& k, const Tensor& v, int64_t kv_len) {
    return run(Path::Decode, q, k, v, kv_len);
}

at::Tensor split_kv_decode(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& workspace,
                           int64_t kv_len, int64_t num_splits) {
    return run(Path::Split, q, k, v, kv_len, &workspace, num_splits);
}
}
