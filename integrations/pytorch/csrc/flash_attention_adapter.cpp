#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdint>
#include <limits>

#include "flash_attention_api.cuh"

namespace {
    void validate_tensor(const at::Tensor& tensor, const char* name) {
        TORCH_CHECK(tensor.defined(), name, " must be defined");
        TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
        TORCH_CHECK(tensor.layout() == at::kStrided, name, " must be strided layout");
        TORCH_CHECK(tensor.scalar_type() == at::kFloat, name, " must be float32");
        TORCH_CHECK(tensor.dim() == 4, name, " must be a rank-4 tensor");
        TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
        TORCH_CHECK(!tensor.requires_grad(), name, " must not require gradients");
        TORCH_CHECK(!tensor.is_neg(), name, " must not be a lazy negative view");
    }
}

at::Tensor flash_attention_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool causal
) {
    validate_tensor(q, "Q");
    validate_tensor(k, "K");
    validate_tensor(v, "V");
    TORCH_CHECK(q.device() == k.device() && k.device() == v.device(),
        "Q, K and V must be on the same device"
    );
    TORCH_CHECK(q.sizes() == k.sizes() && k.sizes() == v.sizes(),
        "Q, K and V must have identical shapes"
    );
    const int64_t B = q.size(0);
    const int64_t H = q.size(1);
    const int64_t N = q.size(2);
    const int64_t D = q.size(3);
    constexpr int64_t max_int = std::numeric_limits<int>::max();
    TORCH_CHECK(B > 0 && H > 0 && N > 0, "B, H and N must be positive");
    TORCH_CHECK(D == 64, "Only head dimension 64 is supported");
    TORCH_CHECK(B <= max_int && H <= max_int && N <= max_int, "Tensor dimensions exceed int range");
    TORCH_CHECK(B <= max_int / H, "B * H exceeds int range");

    const c10::cuda::CUDAGuard device_guard(q.device());

    at::Tensor output = at::empty_like(q);

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.get_device()).stream();

    launch_flash_attention_v2(
        q.data_ptr<float>(),
        k.data_ptr<float>(),
        v.data_ptr<float>(),
        output.data_ptr<float>(),
        static_cast<int>(B),
        static_cast<int>(H),
        static_cast<int>(N),
        static_cast<int>(D),
        causal,
        stream
    );

    return output;
}