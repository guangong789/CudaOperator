"""FP32 MHA on BHND tensors, with explicit opt-in for static KV storage."""
import math
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F


class AttentionBackend(nn.Module, ABC):
    """Scale by 1/sqrt(D). Causal row i sees keys 0 through i, including itself."""

    supports_cached = False

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                *, causal: bool) -> torch.Tensor:
        if not isinstance(causal, bool):
            raise TypeError("causal must be a bool")
        if q.ndim != 4 or min(q.shape) <= 0 or q.shape != k.shape or q.shape != v.shape:
            raise ValueError("Expected matching, nonempty BHND tensors for square MHA")
        self._check_inputs(q, k, v)
        return self._attention(q, k, v, causal)

    @staticmethod
    def _check_inputs(q, k, v):
        if q.device.type not in ("cpu", "cuda") or not (q.device == k.device == v.device):
            raise ValueError("Q, K and V must share a CPU or CUDA device")
        if torch.is_autocast_enabled(q.device.type):
            raise ValueError("Disable autocast for FP32 attention")
        for x in (q, k, v):
            if x.dtype != torch.float32:
                raise TypeError("Expected FP32 Q, K and V")
            if x.layout != torch.strided or x.requires_grad:
                raise ValueError("Expected strided Q, K and V without gradients")

    def forward_cached(self, q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                       *, kv_len: int) -> torch.Tensor:
        """Consume a full prompt or one new query. Storage capacity can exceed kv_len."""
        if not self.supports_cached:
            raise NotImplementedError(f"{type(self).__name__} does not support cached attention")
        self._check_inputs(q, k_cache, v_cache)
        if q.ndim != 4 or min(q.shape) <= 0 or q.size(0) != 1 or k_cache.ndim != 4:
            raise ValueError("Expected nonempty [1,H,T,D] queries and BHND storage")
        _, heads, tokens, dim = q.shape
        capacity = k_cache.size(2)
        if k_cache.shape != (1, heads, capacity, dim) or v_cache.shape != k_cache.shape:
            raise ValueError("Cache must match query batch, heads and head dimension")
        if not k_cache.is_contiguous() or not v_cache.is_contiguous():
            raise ValueError("Expected contiguous full-capacity K/V storage")
        if type(kv_len) is not int or not 1 <= kv_len <= capacity:
            raise ValueError("Invalid visible KV length")
        if tokens not in (1, kv_len):
            raise ValueError("Expected full prefill or one decode token")
        return self._attention_cached(q, k_cache, v_cache, kv_len)

    def _attention_cached(self, q, k_cache, v_cache, kv_len):
        raise NotImplementedError

    @abstractmethod
    def _attention(self, q, k, v, causal):
        """Return [B,H,N,D] on the input device."""


class ReferenceAttention(AttentionBackend):
    def _attention(self, q, k, v, causal):
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        if causal:
            positions = torch.arange(q.size(-2), device=q.device)
            scores.masked_fill_(positions[None, :] > positions[:, None], -math.inf)
        return torch.softmax(scores, dim=-1) @ v


class SDPAAttention(AttentionBackend):
    supports_cached = True

    def _attention_cached(self, q, k_cache, v_cache, kv_len):
        # A decode query sees the entire visible prefix, including its own K/V.
        return self._attention(q, k_cache[:, :, :kv_len], v_cache[:, :, :kv_len],
                               causal=q.size(2) == kv_len)

    def _attention(self, q, k, v, causal):
        return F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, dropout_p=0.0, scale=1 / math.sqrt(q.size(-1))
        )


class NativeAttention(AttentionBackend):
    def _attention(self, q, k, v, causal):
        if not q.is_cuda or q.size(-1) != 64:
            raise ValueError("Native attention requires CUDA and head_dim=64")
        if any(x.is_neg() for x in (q, k, v)):
            raise ValueError("Native attention does not accept lazy negative views")

        # Import only after checking native capabilities. The loader caches the module.
        from integrations.pytorch.load_extension import load_extension

        load_extension()
        return torch.ops.cudaoperator.flash_attention(
            q.contiguous(), k.contiguous(), v.contiguous(), causal
        )
