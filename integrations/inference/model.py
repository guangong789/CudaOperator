"""Stateless, FP32 causal decoder for unpadded batches of equal-length sequences."""
import torch
from torch import nn

from .attention import LayerAppend, SelfAttention
from .backends import AttentionBackend
from .config import ModelConfig
from .primitives import RMSNorm, SwiGLU, TokenIO
from .runtime import RecoverableHostError, RequestState


class DecoderLayer(nn.Module):
    def __init__(self, config: ModelConfig, backend: AttentionBackend):
        super().__init__()
        self.norm1 = RMSNorm(config)
        self.attention = SelfAttention(config, backend)
        self.norm2 = RMSNorm(config)
        self.ffn = SwiGLU(config)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor | range,
                *, append: LayerAppend | None = None) -> torch.Tensor:
        u = x + self.attention(self.norm1(x), position_ids, causal=True, append=append)
        return u + self.ffn(self.norm2(u))


class DecoderModel(nn.Module):
    def __init__(self, config: ModelConfig, backend: AttentionBackend):
        super().__init__()
        if config.num_heads != config.num_kv_heads:
            raise ValueError("DecoderModel supports MHA only")
        self.config = config
        self.io = TokenIO(config)
        # The backend is stateless. Each layer owns its projections and norms.
        self.layers = nn.ModuleList(DecoderLayer(config, backend) for _ in range(config.num_layers))
        self.final_norm = RMSNorm(config)
        self.requires_grad_(False)
        # parameters() visits tied weights once. Leave the RMSNorm scales at one.
        for weight in self.parameters():
            if weight.ndim == 2:
                nn.init.normal_(weight, std=0.02)

    def _validate_inputs(self, input_ids: torch.Tensor, last_token_only: bool) -> None:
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
        if input_ids.size(1) > self.config.max_position_embeddings:
            raise ValueError("Sequence exceeds max_position_embeddings")

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        # One host scalar read on CUDA prevents an out-of-range device lookup.
        if ((input_ids < 0) | (input_ids >= self.config.vocab_size)).any():
            raise RecoverableHostError("Token ID outside vocabulary")
        return self.io(input_ids)

    def _logits(self, x: torch.Tensor, last_token_only: bool) -> torch.Tensor:
        x = self.final_norm(x)
        return self.io.project(x[:, -1:, :] if last_token_only else x)

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, *, last_token_only: bool = False) -> torch.Tensor:
        """Return [B,T,V] or [B,1,V]. All token IDs are real tokens, including zero."""
        self._validate_inputs(input_ids, last_token_only)
        x = self._embed(input_ids)
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        for layer in self.layers:
            x = layer(x, positions)
        return self._logits(x, last_token_only)

    def cached_workspace_numel(self, device: torch.device, *, decode: bool) -> int:
        """Preflight before allocation or append. Serial layers share one scratch buffer."""
        required = 0
        for layer in self.layers:
            backend = layer.attention.backend
            backend.check_cached(self.config, device)
            if decode:
                required = max(required, backend.workspace_numel(self.config))
        return required

    @torch.no_grad()
    def forward_cached(self, input_ids: torch.Tensor, request: RequestState,
                       *, last_token_only: bool = False) -> torch.Tensor:
        """Append one full prompt or one new token. Keep weights fixed for the request."""
        self._validate_inputs(input_ids, last_token_only)
        request.check_model(self.config, input_ids.device)
        batch, tokens = input_ids.shape
        if batch != 1 or (request.committed_length and tokens != 1):
            raise ValueError("Cached execution requires B=1 and single-token decode")
        required = self.cached_workspace_numel(input_ids.device, decode=request.committed_length > 0)
        request.check_workspace(required)

        ctx = request.begin_append(tokens)
        try:
            positions = range(ctx.start, ctx.target_length)
            x = self._embed(input_ids)
            for i, layer in enumerate(self.layers):
                x = layer(x, positions, append=(request, ctx, i))
            logits = self._logits(x, last_token_only)
            request.commit(ctx)
        except RecoverableHostError:
            request.abort(ctx)
            raise
        except BaseException:
            request.fail()
            raise
        return logits
