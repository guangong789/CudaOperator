#pragma once

#include <ATen/core/Tensor.h>
#include <cstdint>

namespace cudaoperator {
    at::Tensor cached_prefill(const at::Tensor& q, const at::Tensor& k,
                              const at::Tensor& v, int64_t kv_len);
    at::Tensor cached_decode(const at::Tensor& q, const at::Tensor& k,
                             const at::Tensor& v, int64_t kv_len);
    at::Tensor split_kv_decode(const at::Tensor& q, const at::Tensor& k,
                               const at::Tensor& v, at::Tensor& workspace,
                               int64_t kv_len, int64_t num_splits);
}
