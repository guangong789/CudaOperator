"""Bias-free self-attention for full sequences and static KV appends."""
import torch
from torch import nn

from .backends import AttentionBackend
from .config import ModelConfig
from .primitives import RotaryEmbedding, _check_features
from .runtime import AppendContext, RequestState

LayerAppend = tuple[RequestState, AppendContext, int]


class SelfAttention(nn.Module):
    def __init__(self, config: ModelConfig, backend: AttentionBackend):
        super().__init__()
        if config.num_heads != config.num_kv_heads:
            raise ValueError("SelfAttention supports MHA only")
        self.config = config
        self.backend = backend
        c = config.hidden_size
        self.qkv = nn.Linear(c, 3 * c, bias=False, dtype=config.dtype)
        self.rope = RotaryEmbedding(config)
        self.out_proj = nn.Linear(c, c, bias=False, dtype=config.dtype)
        self.requires_grad_(False)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | range,
                *, causal: bool = True, append: LayerAppend | None = None) -> torch.Tensor:
        """Project only the supplied tokens. Cache rotated keys and unrotated values."""
        cfg = self.config
        _check_features(hidden_states, cfg.hidden_size)
        if hidden_states.ndim != 3 or min(hidden_states.shape) <= 0:
            raise ValueError("Expected nonempty [B,T,C] hidden states")
        if hidden_states.device != self.qkv.weight.device:
            raise ValueError("Hidden states and module must share a device")
        if hidden_states.requires_grad or torch.is_autocast_enabled(hidden_states.device.type):
            raise ValueError("Expected FP32 inference with gradients and autocast disabled")
        if append is not None:
            request, ctx, layer_idx = append
            if causal is not True or position_ids != range(ctx.start, ctx.target_length):
                raise ValueError("Cached attention requires causal, absolute append positions")

        # Each projection is a view into [B,T,3C]. Only the backend may need packed BHND.
        parts = self.qkv(hidden_states).chunk(3, dim=-1)
        q, k, v = (x.unflatten(-1, (cfg.num_heads, cfg.head_dim)).transpose(1, 2)
                   for x in parts)
        q, k = self.rope(q, k, position_ids)
        if append is None:
            attended = self.backend(q, k, v, causal=causal)
        else:
            request.write(ctx, layer_idx, k, v)
            keys, values, length = request.visible_storage(ctx, layer_idx)
            workspace = request.borrow_workspace(ctx) if ctx.start else None
            attended = self.backend.forward_cached(q, keys, values, kv_len=length,
                                                   workspace=workspace)
        merged = attended.transpose(1, 2).flatten(2)
        return self.out_proj(merged)
