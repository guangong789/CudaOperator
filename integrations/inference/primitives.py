"""FP32 decoder primitives. Call under torch.no_grad() with autocast disabled."""
import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


def _check_features(x: torch.Tensor, width: int):
    if x.dtype != torch.float32:
        raise TypeError("Expected FP32 features")
    if x.ndim == 0 or x.size(-1) != width:
        raise ValueError(f"Expected final feature dimension {width}")


class RMSNorm(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.eps = config.rms_norm_eps
        self.weight = nn.Parameter(torch.ones(config.hidden_size, dtype=config.dtype),
                                   requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_features(x, self.weight.numel())
        inv_rms = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * (x * inv_rms)


class RotaryEmbedding(nn.Module):
    """Rotate Q and K in BHND layout using absolute positions [N] or [B,N]."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        # Round only the final coefficients to FP32, even at large positions.
        half = config.head_dim // 2
        exponent = torch.arange(half, dtype=torch.float64) / half
        positions = torch.arange(config.max_position_embeddings, dtype=torch.float64)
        phase = positions[:, None] * config.rope_theta ** (-exponent)
        self.register_buffer("cos", phase.cos().to(config.dtype), persistent=False)
        self.register_buffer("sin", phase.sin().to(config.dtype), persistent=False)

    @staticmethod
    def _rotate(x, cos, sin):
        first, second = x.chunk(2, dim=-1)
        return torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor,
                position_ids: torch.Tensor | range) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.config
        if q.ndim != 4 or k.ndim != 4:
            raise ValueError("Q and K must have rank 4")
        b, h, n, d = q.shape
        if b == 0 or n == 0 or h != cfg.num_heads or k.shape != (b, cfg.num_kv_heads, n, d):
            raise ValueError("Expected matching nonempty B,N and configured Q/K head counts")
        _check_features(q, cfg.head_dim)
        _check_features(k, cfg.head_dim)
        if not (q.device == k.device == self.cos.device):
            raise ValueError("Q, K and RoPE buffers must share a device")
        if isinstance(position_ids, range):
            # A contiguous append uses host bounds and borrowed rows, no CUDA scalar read.
            start, stop = position_ids.start, position_ids.stop
            if (position_ids.step != 1 or stop - start != n or start < 0
                    or stop > cfg.max_position_embeddings):
                raise ValueError("Invalid contiguous position range")
            cos, sin = self.cos[start:stop], self.sin[start:stop]
            return self._rotate(q, cos, sin), self._rotate(k, cos, sin)
        if position_ids.device != q.device:
            raise ValueError("Q, K, positions and RoPE buffers must share a device")
        if position_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Position IDs must be int32 or int64")
        if position_ids.shape not in ((n,), (b, n)):
            raise ValueError("Position IDs must have shape [N] or [B,N]")
        if ((position_ids < 0) | (position_ids >= cfg.max_position_embeddings)).any():
            raise ValueError("Position ID outside configured context")
        # [1 or B, 1, N, D/2] broadcasts across heads, including unequal Q/K counts.
        ids = position_ids.reshape(-1, 1, n)
        cos, sin = self.cos[ids], self.sin[ids]
        return self._rotate(q, cos, sin), self._rotate(k, cos, sin)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        c, f = config.hidden_size, config.intermediate_size
        self.gate_up = nn.Linear(c, 2 * f, bias=config.linear_bias, dtype=config.dtype)
        self.down = nn.Linear(f, c, bias=config.linear_bias, dtype=config.dtype)
        self.requires_grad_(False)

    def project_gate_up(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _check_features(x, self.gate_up.in_features)
        return self.gate_up(x).chunk(2, dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.project_gate_up(x)
        return self.down(F.silu(gate) * up)


class TokenIO(nn.Module):
    """Embedding and vocabulary projection. Move the pair as one module."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.tied = config.tie_word_embeddings
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size, dtype=config.dtype)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size,
                                 bias=config.linear_bias, dtype=config.dtype)
        if self.tied:
            self.lm_head.weight = self.embedding.weight
        self.requires_grad_(False)

    def _apply(self, fn, recurse=True):
        # Module.to() may replace the two submodules' Parameters independently.
        super()._apply(fn, recurse=recurse)
        if self.tied:
            self.lm_head.weight = self.embedding.weight
        return self

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        _check_features(hidden, self.lm_head.in_features)
        return self.lm_head(hidden)
