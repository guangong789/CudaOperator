"""D3 allocator observations. Run each series in a fresh validate_system process."""
import weakref

import torch

from ..backends import NativeCachedAttention
from ..engine import InferenceEngine
from ..model import DecoderModel
from ...testing.inference_support import CFG, DEVICE, tokens


def sample(phase):
    torch.cuda.current_stream().synchronize()
    return dict(phase=phase, allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(), peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


class ObservedEngine(InferenceEngine):
    """Do not let hooks, mocks, or diagnostic records retain a request or its tensors."""

    def _step(self, ids, request):
        first = request.committed_length == 0
        if first:
            self.refs = [weakref.ref(x) for x in (request, request._cache, request._cache._storage,
                                                 request._workspace)]
            self.samples.append(sample("created"))
        logits = super()._step(ids, request)
        if first or len(self.samples) == 3:
            self.samples.append(sample("prefill" if first else "decode1"))
        return logits


def run(report, variable):
    # Each tuple specifies prompt, budget and physical capacity, respectively.
    fixed = (31, 4, 2048)
    shapes = [(1, 2, 8), (31, 8, 64), (511, 3, 1024), (1024, 4, 1536), (1984, 5, 2048)]
    report["initial"] = sample("initial")
    backend = NativeCachedAttention(decode_algorithm="split_kv", num_splits=32)
    model = DecoderModel(CFG, backend).to(DEVICE).eval()
    engine = ObservedEngine(model)
    report["model"] = sample("model")
    report["parameter_buffer_bytes"] = sum(x.nbytes for x in (*model.parameters(), *model.buffers()))
    # Prompt views always borrow the same storage, including at the release checkpoint.
    ids = tokens(CFG.max_position_embeddings)
    kv_per_token = CFG.num_layers * 2 * CFG.num_kv_heads * CFG.head_dim * 4
    report["workspace_bytes"] = backend.workspace_numel(CFG) * 4
    report["kv_bytes_per_token"] = kv_per_token

    def request(p, g, cap):
        torch.cuda.current_stream().synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = sample("before")
        engine.samples = [start]
        result = engine.generate(ids[:, :p], max_new_tokens=g, capacity=cap)
        assert result.committed_length == p + g - 1
        del result
        engine.samples.append(sample("released"))
        alive = [ref() is not None for ref in engine.refs]
        assert engine._active is None
        return dict(prompt=p, budget=g, capacity=cap, alive=alive, samples=engine.samples,
                    static_bytes=cap * kv_per_token + report["workspace_bytes"])

    # Prime only the smallest shape in the variable series so reservations remain visible.
    for _ in range(5):
        request(*(shapes[0] if variable else fixed))
    report["warm"] = sample("warm")
    rows = report["requests"] = []
    for i in range(100):
        row = request(*(shapes[i % len(shapes)] if variable else fixed))
        rows.append(row)
        if i + 1 in (1, 10, 25, 50, 100):
            print(i+1, row)
    report["final"] = sample("final")
    assert not any(any(row["alive"]) for row in rows)
