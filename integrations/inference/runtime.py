"""Single-owner static KV storage and append state for one unpadded MHA request.

Create, use and consume borrowed views on the same host thread and CUDA stream.
Inputs must already be ordered on that stream. Commit and termination never wait
for the device. Keep storage alive through pending work and do not hand it off.
PyTorch views remain writable. Callers must treat borrowed history as read-only.
"""
from dataclasses import dataclass, field
from enum import Enum, auto
from threading import current_thread

import torch

from .config import ModelConfig


def _index(value: int, name: str, minimum: int, maximum: int) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")


class StaticKVCache:
    """Physical [L,2,1,H,capacity,D] storage. Raw views have no validity guarantee."""

    def __init__(self, config: ModelConfig, capacity: int, device: torch.device | str):
        if config.num_heads != config.num_kv_heads:
            raise ValueError("Static KV storage supports MHA only")
        _index(capacity, "capacity", 1, config.max_position_embeddings)
        device = torch.device(device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Expected a CPU or CUDA device")
        self._owner = current_thread()
        self._stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        # The cache can outlive the inference_mode scope in which it is allocated.
        with torch.inference_mode(False):
            self._storage = torch.empty(
                config.num_layers, 2, 1, config.num_kv_heads, capacity, config.head_dim,
                dtype=torch.float32, device=device,
            )

    @property
    def capacity(self) -> int:
        return self._storage.size(-2)

    @property
    def num_layers(self) -> int:
        return self._storage.size(0)

    @property
    def device(self) -> torch.device:
        return self._storage.device

    @property
    def stream(self) -> torch.cuda.Stream | None:
        return self._stream

    def _check_owner(self) -> None:
        if current_thread() is not self._owner:
            raise RuntimeError("Cache belongs to another host thread")
        if self._stream is not None and torch.cuda.current_stream(self._storage.device) != self._stream:
            raise RuntimeError("Cache belongs to another CUDA stream")

    def storage_for_layer(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        self._check_owner()
        _index(layer_idx, "layer_idx", 0, self.num_layers - 1)
        return self._storage[layer_idx].unbind(0)

    def prefix(self, layer_idx: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow physical views. Only the request knows the committed length."""
        _index(length, "length", 0, self.capacity)
        k, v = self.storage_for_layer(layer_idx)
        return k[:, :, :length], v[:, :, :length]

    @torch.no_grad()
    def write(self, layer_idx: int, start: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Copy both strided inputs into a disjoint destination interval."""
        keys, values = self.storage_for_layer(layer_idx)
        _index(start, "start", 0, self.capacity - 1)
        if k.ndim != 4 or k.shape != v.shape:
            raise ValueError("Expected matching [1,H,T,D] inputs")
        length = k.size(2)
        _index(length, "length", 1, self.capacity - start)
        end = start + length
        dst_k, dst_v = keys[:, :, start:end], values[:, :, start:end]
        if k.shape != dst_k.shape:
            raise ValueError("Expected batch size 1 and configured head count and dimension")
        for x in (k, v):
            if x.device != keys.device or x.layout != torch.strided:
                raise ValueError("Expected strided K/V on the cache device")
            if x.dtype != torch.float32:
                raise TypeError("Expected FP32 K/V")
        dst_k.copy_(k)
        dst_v.copy_(v)


@dataclass(frozen=True, eq=False)
class AppendContext:
    """Identity is unique per begin_append, even on a retry of the same range."""

    start: int
    append_length: int
    _written: set[int] = field(default_factory=set, init=False, repr=False)

    @property
    def target_length(self) -> int:
        return self.start + self.append_length

    @property
    def written_layers(self) -> frozenset[int]:
        """Layers with both copies submitted, regardless of GPU completion."""
        return frozenset(self._written)


class RequestStatus(Enum):
    READY = auto()
    APPENDING = auto()
    FINISHED = auto()
    FAILED = auto()


class RecoverableHostError(ValueError):
    """Explicitly safe to abort. Never use for unknown execution or CUDA errors."""


class RequestState:
    """Own a private cache and optional, exclusively donated scratch on its stream.

    The caller must order injected storage on this stream and never lend it to
    another live request. Scratch has no history and is not rolled back on abort.
    """

    def __init__(self, request_id: str, config: ModelConfig, capacity: int,
                 device: torch.device | str, *, workspace: torch.Tensor | None = None):
        self.request_id = request_id
        self._config = config
        self._cache = StaticKVCache(config, capacity, device)
        self._committed_length = 0
        self._status = RequestStatus.READY
        self._active: AppendContext | None = None
        self._workspace = workspace
        self.check_workspace(0)

    @property
    def stream(self) -> torch.cuda.Stream | None:
        return self._cache.stream

    @property
    def committed_length(self) -> int:
        return self._committed_length

    @property
    def status(self) -> RequestStatus:
        return self._status

    @property
    def active(self) -> AppendContext | None:
        return self._active

    def _require(self, *allowed: RequestStatus) -> None:
        self._cache._check_owner()
        if self.status not in allowed:
            raise RuntimeError(f"Invalid operation in {self.status.name}")

    def _require_active(self, ctx: AppendContext) -> None:
        self._require(RequestStatus.APPENDING)
        if ctx is not self._active:
            raise RuntimeError("Foreign or stale append context")

    def prefix(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Borrow read-only views of committed history, even during an append."""
        self._require(RequestStatus.READY, RequestStatus.APPENDING)
        return self._cache.prefix(layer_idx, self.committed_length)

    def check_model(self, config: ModelConfig, device: torch.device) -> None:
        self._require(RequestStatus.READY)
        if config != self._config or device != self._cache.device:
            raise ValueError("Request and model must share configuration and device")

    def _validate_workspace(self) -> None:
        w = self._workspace
        if w is None:
            return
        if not isinstance(w, torch.Tensor) or w.dtype != torch.float32:
            raise TypeError("Workspace must be an FP32 tensor")
        if w.device != self._cache.device or w.layout != torch.strided:
            raise ValueError("Expected strided workspace on the cache device")
        if w.ndim != 1 or not w.is_contiguous() or w.numel() == 0:
            raise ValueError("Expected nonempty contiguous 1D workspace")
        if w.requires_grad or w.is_inference() or w.is_neg():
            raise ValueError("Workspace must be a normal tensor without gradients or lazy negation")
        if torch._C._is_alias_of(w, self._cache._storage):
            raise ValueError("Workspace must have independent storage")

    def check_workspace(self, required: int) -> None:
        self._require(RequestStatus.READY)
        self._validate_workspace()
        if required and (self._workspace is None or self._workspace.numel() < required):
            raise ValueError(f"Request needs a workspace with at least {required} FP32 elements")

    def borrow_workspace(self, ctx: AppendContext) -> torch.Tensor | None:
        """Borrow only for operations ordered on this active append's stream."""
        self._require_active(ctx)
        self._validate_workspace()
        return self._workspace

    def visible_storage(
        self, ctx: AppendContext, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Borrow full-capacity views for this append only. Read only [:,:,:kv_len]."""
        self._require_active(ctx)
        _index(layer_idx, "layer_idx", 0, self._cache.num_layers - 1)
        if self.committed_length != ctx.start or ctx.target_length > self._cache.capacity:
            raise RuntimeError("Invalid active append interval")
        if layer_idx not in ctx._written:
            raise RuntimeError("Layer has not been written in this append")
        k, v = self._cache.storage_for_layer(layer_idx)
        return k, v, ctx.target_length

    def begin_append(self, append_length: int) -> AppendContext:
        self._require(RequestStatus.READY)
        _index(append_length, "append_length", 1, self._cache.capacity)
        if self.committed_length + append_length > self._cache.capacity:
            raise ValueError("Append exceeds remaining capacity")
        self._active = AppendContext(self.committed_length, append_length)
        self._status = RequestStatus.APPENDING
        return self._active

    def write(self, ctx: AppendContext, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        self._require_active(ctx)
        _index(layer_idx, "layer_idx", 0, self._cache.num_layers - 1)
        if layer_idx in ctx._written:
            raise RuntimeError("Layer already written")
        if k.ndim != 4 or k.size(2) != ctx.append_length:
            raise ValueError("K/V length must match the append interval")
        self._cache.write(layer_idx, ctx.start, k, v)
        ctx._written.add(layer_idx)

    def commit(self, ctx: AppendContext) -> None:
        """Call only after the entire forward has been submitted successfully."""
        self._require_active(ctx)
        if len(ctx._written) != self._cache.num_layers:
            raise RuntimeError("Incomplete layer writes")
        self._committed_length = ctx.target_length
        self._active = None
        self._status = RequestStatus.READY

    def abort(self, ctx: AppendContext) -> None:
        """Only for known recoverable host errors. A retry must rewrite every layer."""
        self._require_active(ctx)
        self._active = None
        self._status = RequestStatus.READY

    def finish(self) -> None:
        self._require(RequestStatus.READY)
        self._status = RequestStatus.FINISHED

    def fail(self) -> None:
        """Terminal, including suspected device failures. Never recycle the cache here."""
        self._require(RequestStatus.READY, RequestStatus.APPENDING)
        self._active = None
        self._status = RequestStatus.FAILED
