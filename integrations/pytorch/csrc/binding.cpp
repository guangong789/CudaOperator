#include <torch/extension.h>

at::Tensor flash_attention_forward(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    bool causal
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "flash_attention",
        &flash_attention_forward,
        "Flash Attention V2 forward (CUDA)"
    );
}
