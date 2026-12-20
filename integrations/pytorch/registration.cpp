#include "cached_attention_adapter.h"
#include <torch/library.h>

at::Tensor flash_attention_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool causal
);

TORCH_LIBRARY(cudaoperator, m) {
    m.def("flash_attention(Tensor q, Tensor k, Tensor v, bool causal) -> Tensor");
    m.def("cached_prefill(Tensor q, Tensor k_cache, Tensor v_cache, int kv_len) -> Tensor");
    m.def("cached_decode(Tensor q, Tensor k_cache, Tensor v_cache, int kv_len) -> Tensor");
    m.def("split_kv_decode(Tensor q, Tensor k_cache, Tensor v_cache, Tensor(a!) workspace, "
          "int kv_len, int num_splits) -> Tensor");
}

TORCH_LIBRARY_IMPL(cudaoperator, CUDA, m) {
    m.impl("flash_attention", &flash_attention_forward);
    m.impl("cached_prefill", &cudaoperator::cached_prefill);
    m.impl("cached_decode", &cudaoperator::cached_decode);
    m.impl("split_kv_decode", &cudaoperator::split_kv_decode);
}

// Let the adapter reject lazy negatives before the default fallback packs them.
TORCH_LIBRARY_IMPL(cudaoperator, Negative, m) {
    m.impl("cached_prefill", torch::CppFunction::makeFallthrough());
    m.impl("cached_decode", torch::CppFunction::makeFallthrough());
    m.impl("split_kv_decode", torch::CppFunction::makeFallthrough());
}
