#include <torch/library.h>

at::Tensor flash_attention_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool causal
);

TORCH_LIBRARY(cudaoperator, m) {
    m.def("flash_attention(Tensor q, Tensor k, Tensor v, bool causal) -> Tensor");
}

TORCH_LIBRARY_IMPL(cudaoperator, CUDA, m) {
    m.impl("flash_attention", &flash_attention_forward);
}