"""Square FP32 MHA on strided [batch, head, token, feature] tensors."""
import math
from abc import ABC, abstractmethod

import torch
from torch import nn
from torch.nn import functional as F


class AttentionBackend(nn.Module, ABC):
    """Scale by 1/sqrt(D). Causal row i sees keys 0 through i, including itself."""

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                *, causal: bool) -> torch.Tensor:
        if not isinstance(causal, bool):
            raise TypeError("causal must be a bool")
        if q.ndim != 4 or min(q.shape) <= 0 or q.shape != k.shape or q.shape != v.shape:
            raise ValueError("Expected matching, nonempty BHND tensors for square MHA")
        if q.device.type not in ("cpu", "cuda") or not (q.device == k.device == v.device):
            raise ValueError("Q, K and V must share a CPU or CUDA device")
        if torch.is_autocast_enabled(q.device.type):
            raise ValueError("Disable autocast for FP32 attention")
        for x in (q, k, v):
            if x.dtype != torch.float32:
                raise TypeError("Expected FP32 Q, K and V")
            if x.layout != torch.strided or x.requires_grad:
                raise ValueError("Expected strided Q, K and V without gradients")
        return self._attention(q, k, v, causal)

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
