"""M07.4-C only. Fixed-budget CUDA greedy generation without streaming or EOS."""
from functools import partial

import torch

from ...testing.model_fixtures import engines
from ...testing.numerical import SEED
from ..engine import GenerationResult, InferenceEngine
from ..model import DecoderModel
from ..runtime import RecoverableHostError, RequestState, RequestStatus, _index
from ...pytorch.load_extension import ROOT, load_extension

ROOT_C = ROOT / "out/integrations/inference/m074c"
CASES = ((31, 1), (31, 16), (512, 64), (31, 256), (1792, 256))
FACTORS = {"control": (False, False), "B": (True, False),
           "C": (False, True), "D": (True, True)}


class _Decoder(DecoderModel):
    # One-shot identity, armed only between internal selection and the next embed.
    _pending = None

    def _embed(self, input_ids):
        pending = self._pending
        if pending is not None:
            self._pending = None
            ids, request = pending
            if ids is not input_ids or request.status is not RequestStatus.APPENDING:
                raise RuntimeError("Stale internal selection")
            return self.io(input_ids)
        return super()._embed(input_ids)


class _Experiment(InferenceEngine):
    def _buffer(self, budget, device):
        return torch.empty(budget, device=device, dtype=torch.long)

    @torch.no_grad()
    def generate(self, prompt_ids, *, max_new_tokens, eos_token_id=None, capacity=None,
                 variant="control"):
        if eos_token_id is not None:
            raise NotImplementedError("Fixed budget only")
        trusted, resident = FACTORS[variant]
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("This engine already has an active generation")
        try:
            if not isinstance(prompt_ids, torch.Tensor):
                raise TypeError("prompt_ids must be a tensor")
            self.model._validate_inputs(prompt_ids, last_token_only=True)
            if prompt_ids.size(0) != 1 or not prompt_ids.is_cuda:
                raise ValueError("Expected one CUDA prompt")
            cfg = self.model.config
            p, g = prompt_ids.size(1), max_new_tokens
            limit = cfg.max_position_embeddings
            _index(g, "max_new_tokens", 0, limit + 1 - p)
            required = p + g - 1 if g else 0
            if capacity is not None:
                _index(capacity, "capacity", max(1, required), limit)
            if ((prompt_ids < 0) | (prompt_ids >= cfg.vocab_size)).any():
                raise ValueError("Prompt token ID outside vocabulary")
            if not g:
                return GenerationResult((), "MAX_NEW_TOKENS", p, 0)

            self._serial += 1
            capacity = required if capacity is None else capacity
            numel = self.model.cached_workspace_numel(prompt_ids.device, decode=g > 1)
            workspace = None
            if numel:
                with torch.inference_mode(False):
                    workspace = torch.empty(numel, dtype=torch.float32, device=prompt_ids.device)
            request = RequestState(str(self._serial), cfg, capacity, prompt_ids.device,
                                   workspace=workspace)
            self._active = request
            generated = self._buffer(g, prompt_ids.device) if resident else []
            ids = prompt_ids
            for i in range(g):
                logits = self._step(ids, request)
                if logits.size(-1) != cfg.vocab_size:
                    raise RuntimeError("Invalid vocabulary projection")
                ids = logits.argmax(dim=-1)
                if resident:
                    generated[i].copy_(ids.view(()))
                else:
                    generated.append(ids.item())
                if trusted and i + 1 < g:
                    self.model._pending = (ids, request)
            if resident:
                generated = generated.cpu().tolist()
            request.finish()
            return GenerationResult(tuple(generated), "MAX_NEW_TOKENS", p, request.committed_length)
        except RecoverableHostError:
            raise
        except BaseException:
            if self._active is not None and self._active.status in (
                    RequestStatus.READY, RequestStatus.APPENDING):
                self._active.fail()
            raise
        finally:
            self.model._pending = None
            self._active = None
            self._busy.release()


def setup():
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    load_extension()
    paths = {}
    for name, prod in engines().items():
        # A uses the unmodified production class. Share actual modules and storage.
        src = prod.model
        trial = _Decoder(src.config, src.layers[0].attention.backend)
        trial.io, trial.layers, trial.final_norm = src.io, src.layers, src.final_norm
        trial.eval()
        assert all(a is b for a, b in zip(trial.parameters(), src.parameters(), strict=True))
        assert all(a is b for a, b in zip(trial.buffers(), src.buffers(), strict=True))
        exp = _Experiment(trial)
        paths[name] = {"A": prod, **dict.fromkeys(FACTORS, exp)}
    return paths


def call(engine, variant, ids, g):
    options = {} if variant == "A" else {"variant": variant}
    return partial(engine.generate, ids, max_new_tokens=g, capacity=2048, **options)
