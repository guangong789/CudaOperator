"""Stateless, FP32 causal decoder for unpadded batches of equal-length sequences."""
import torch
from torch import nn

from .attention import SelfAttention
from .backends import AttentionBackend
from .config import ModelConfig
from .primitives import RMSNorm, SwiGLU, TokenIO


class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, backend: AttentionBackend):
        super().__init__()
        self.norm1 = RMSNorm(config)
        self.attention = SelfAttention(config, backend)
        self.norm2 = RMSNorm(config)
        self.ffn = SwiGLU(config)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        u = x + self.attention(self.norm1(x), position_ids, causal=True)
        return u + self.ffn(self.norm2(u))


class DecoderModel(nn.Module):
    def __init__(self, config: ModelConfig, backend: AttentionBackend):
        super().__init__()
        if config.num_heads != config.num_kv_heads:
            raise ValueError("DecoderModel supports MHA only")
        self.config = config
        self.io = TokenIO(config)
        # The three backends are stateless. Each layer owns its projections and norms.
        self.layers = nn.ModuleList(DecoderLayer(config, backend) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config)
        self.requires_grad_(False)
        # parameters() visits tied weights once. Leave the RMSNorm scales at one.
        for weight in self.parameters():
            if weight.ndim == 2:
                nn.init.normal_(weight, std=0.02)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, *, last_token_only: bool = False) -> torch.Tensor:
        """Return [B,T,V] or [B,1,V]. All token IDs are real tokens, including zero."""
        if not isinstance(last_token_only, bool):
            raise TypeError("last_token_only must be a bool")
        if input_ids.layout != torch.strided or input_ids.ndim != 2 or min(input_ids.shape) == 0:
            raise ValueError("Expected a nonempty strided [B,T] tensor")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("Token IDs must be int32 or int64")
        device = self.io.embedding.weight.device
        if device.type not in ("cpu", "cuda") or input_ids.device != device:
            raise ValueError("Token IDs and model must share a CPU or CUDA device")
        if self.io.embedding.weight.dtype != torch.float32 or torch.is_autocast_enabled(device.type):
            raise ValueError("Expected an FP32 model with autocast disabled")
        length = input_ids.size(1)
        if length > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds max_position_embeddings")
        # Validate before embedding lookup to avoid a CUDA device-side assertion.
        if ((input_ids < 0) | (input_ids >= self.config.vocab_size)).any():
            raise ValueError("Token ID outside vocabulary")

        positions = torch.arange(length, device=device)
        x = self.io(input_ids)
        for layer in self.layers:
            x = layer(x, positions)
        x = self.final_norm(x)
        return self.io.project(x[:, -1:, :] if last_token_only else x)
