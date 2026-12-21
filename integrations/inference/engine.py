"""Single-request greedy inference on a fixed decoder and its cached backend."""
from dataclasses import dataclass
from threading import Lock
from typing import Literal

import torch

from .model import DecoderModel
from .runtime import RecoverableHostError, RequestState, RequestStatus, _index


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """New IDs include a generated EOS. The final ID has no committed KV entry."""

    generated_token_ids: tuple[int, ...]
    stop_reason: Literal["EOS", "MAX_NEW_TOKENS"]
    prompt_length: int
    committed_length: int

    @property
    def generated_count(self) -> int:
        return len(self.generated_token_ids)


class InferenceEngine:
    """Keep model weights, buffers and device fixed throughout each generate call."""

    def __init__(self, model: DecoderModel):
        if any(not layer.attention.backend.supports_cached for layer in model.layers):
            raise NotImplementedError("Generation requires a cached attention backend")
        self._model = model
        self._busy = Lock()
        self._active: RequestState | None = None
        self._serial = 0

    @property
    def model(self) -> DecoderModel:
        return self._model

    def _step(self, ids: torch.Tensor, request: RequestState) -> torch.Tensor:
        if self._active is None or request is not self._active:
            raise RuntimeError("Foreign or inactive generation request")
        return self.model.forward_cached(ids, request, last_token_only=True)

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, *, max_new_tokens: int,
                 eos_token_id: int | None = None, capacity: int | None = None) -> GenerationResult:
        """Validate the full budget, then run one prefill and at most G-1 decode calls."""
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("This engine already has an active generation")
        try:
            if not isinstance(prompt_ids, torch.Tensor):
                raise TypeError("prompt_ids must be a tensor")
            self.model._validate_inputs(prompt_ids, last_token_only=True)
            if prompt_ids.size(0) != 1:
                raise ValueError("Generation requires a single [1,P] prompt")
            cfg = self.model.config
            p = prompt_ids.size(1)
            limit = cfg.max_position_embeddings
            _index(max_new_tokens, "max_new_tokens", 0, limit + 1 - p)
            if eos_token_id is not None:
                _index(eos_token_id, "eos_token_id", 0, cfg.vocab_size - 1)
            required = p + max_new_tokens - 1 if max_new_tokens else 0
            if capacity is not None:
                _index(capacity, "capacity", max(1, required), limit)
            # Reject bad prompts before allocation, including for a zero budget.
            if ((prompt_ids < 0) | (prompt_ids >= cfg.vocab_size)).any():
                raise ValueError("Prompt token ID outside vocabulary")
            if not max_new_tokens:
                return GenerationResult((), "MAX_NEW_TOKENS", p, 0)

            self._serial += 1
            capacity = required if capacity is None else capacity
            numel = self.model.cached_workspace_numel(prompt_ids.device, decode=max_new_tokens > 1)
            workspace = None
            if numel:
                with torch.inference_mode(False):
                    workspace = torch.empty(numel, dtype=torch.float32, device=prompt_ids.device)
            request = RequestState(str(self._serial), cfg, capacity, prompt_ids.device,
                                   workspace=workspace)
            self._active = request
            generated = []
            ids = prompt_ids
            reason = "MAX_NEW_TOKENS"
            for _ in range(max_new_tokens):
                logits = self._step(ids, request)
                # Only a subsequent forward will commit this pending token.
                ids = logits.argmax(dim=-1)
                token = ids.item()
                generated.append(token)
                if token == eos_token_id:
                    reason = "EOS"
                    break
            request.finish()
            return GenerationResult(tuple(generated), reason, p, request.committed_length)
        except RecoverableHostError:
            # forward_cached has already aborted the append. Never retry implicitly.
            raise
        except BaseException:
            # Also cover errors during selection, after a successful model commit.
            live = (RequestStatus.READY, RequestStatus.APPENDING)
            if self._active is not None and self._active.status in live:
                self._active.fail()
            raise
        finally:
            self._active = None
            self._busy.release()
