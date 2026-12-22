"""Eager dispatch diagnostics. Install hooks only inside a validation scope."""
from collections import Counter
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from ..inference.runtime import RequestState
from .inference_support import CFG, SIZE
from .tensor_metadata import metadata


class ScalarReads(TorchDispatchMode):
    """Count dispatcher-visible scalar extractions, not all possible synchronization."""

    def __init__(self):
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


class Trace(TorchDispatchMode):
    """Record actual dispatcher arguments. Keep no activation tensors alive."""
    def __init__(self, engine):
        super().__init__()
        self.engine = engine
        self.calls, self.allocations, self.layout = [], [], []
        self.sdpa = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name
        if name == "aten::empty" and out.shape == (SIZE,):
            self.allocations.append(dict(**metadata(out), hot=self.engine._active is not None,
                                         inference=out.is_inference()))
        if "scaled_dot_product" in name:
            self.sdpa += 1
        if not name.startswith("cudaoperator::"):
            return out
        req = self.engine._active
        ctx = req.active
        i = len(ctx.written_layers) - 1
        k, v, length = req.visible_storage(ctx, i)
        q, keys, values = args[:3]
        assert metadata(k) == metadata(keys) and metadata(v) == metadata(values)
        assert req.stream == torch.cuda.current_stream()
        split = name == "cudaoperator::split_kv_decode"
        assert args[4 if split else 3] == length
        ws = args[3] if split else None
        if split:
            assert ws is req.borrow_workspace(ctx)
        self.calls.append(dict(op=name.split("::")[1], layer=i, length=length,
                               q_len=q.size(2), splits=args[5] if split else None,
                               ws=ws.data_ptr() if split else None, stream=req.stream.cuda_stream))
        if i == 1 and self.layout:
            self.layout[-1].update(cache_k=metadata(k), cache_v=metadata(v), q=metadata(q),
                                   k=metadata(keys), v=metadata(values), output=metadata(out),
                                   workspace=metadata(ws) if split else None)
        return out

    def hooks(self, stack):
        # Layer 1 has nonzero K and V offsets. Capture V at the cache write boundary.
        attn = self.engine.model.layers[1].attention
        write = RequestState.write

        def record_write(req, ctx, index, k, v):
            if index == 1:
                self.layout[-1]["v_raw"] = metadata(v)
            write(req, ctx, index, k, v)

        def rope(module, inputs, outputs):
            self.layout[-1].update(pre_q=metadata(inputs[0]), pre_k=metadata(inputs[1]),
                                   post_q=metadata(outputs[0]), post_k=metadata(outputs[1]))

        stack.enter_context(patch.object(RequestState, "write", record_write))
        stack.enter_context(attn.qkv.register_forward_hook(
            lambda m, xs, y: self.layout.append(dict(fused=metadata(y)))))
        stack.enter_context(attn.rope.register_forward_hook(rope))
        stack.enter_context(attn.out_proj.register_forward_pre_hook(
            lambda m, xs: self.layout[-1].update(merged=metadata(xs[0]))))


def check_dispatch(name, trace, generated):
    counts = Counter(call["op"] for call in trace.calls)
    if name == "sdpa":
        assert not counts
    else:
        decode = "cached_decode" if name == "c1" else "split_kv_decode"
        expected = ["cached_prefill"] * CFG.num_layers if generated else []
        expected += [decode] * (CFG.num_layers * max(generated - 1, 0))
        assert [call["op"] for call in trace.calls] == expected and not trace.sdpa
        if name.startswith("s") and generated > 1:
            ptrs = {c["ws"] for c in trace.calls if c["op"] == decode}
            assert len(ptrs) == 1 and None not in ptrs
    return counts
