"""Separate contract, lifetime and continuous Nsight captures. No formal timing."""
import argparse
import json
from contextlib import ExitStack
from unittest.mock import patch

import torch

from .ablation import CASES, call, setup
from ..runtime import RecoverableHostError, RequestState, RequestStatus
from ...testing.inference_support import CFG, DEVICE, greedy_reference, metrics, reject, tokens
from ...testing.dispatcher_trace import Trace, check_dispatch


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


class Audit(Trace):
    scalar = final = 0
    argmax = None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = super().__torch_dispatch__(func, types, args, kwargs)
        name = func._schema.name
        if name in ("aten::is_nonzero", "aten::item", "aten::_local_scalar_dense"):
            self.scalar += 1
        if name == "aten::argmax":
            self.argmax = out
        if name in ("aten::to", "aten::_to_copy") and args[0].is_cuda and not out.is_cuda:
            self.final += 1
        return out


def inspect_run(engine, v, ids, g, name, expected, ref, baseline):
    p = ids.size(1)
    trace = Audit(engine)
    history, scores, checks, ranges, requests, buffers = [], [], [], [], [], []
    step = engine._step

    def observe(x, req):
        start = req.committed_length
        assert x is (ids if not start else trace.argmax)
        if buffers:
            assert not torch._C._is_alias_of(buffers[0], x)
        storage = req._cache._storage
        if not start:
            requests.append(req)
            history.append(torch.empty_like(storage))
        assert req is requests[0] and start == (p + len(scores) - 1 if scores else 0)
        scores.append(step(x, req))
        end = req.committed_length
        assert end == p + len(scores) - 1
        if start:
            checks.append((history[0][..., :start, :] == storage[..., :start, :]).all())
        history[0][..., start:end, :].copy_(storage[..., start:end, :])
        return scores[-1]

    def position(module, args):
        ranges.append(args[2])

    with ExitStack() as stack:
        if v in "CD":
            allocate = engine._buffer

            def capture(*args):
                buffers.append(allocate(*args))
                return buffers[-1]

            stack.enter_context(patch.object(engine, "_buffer", capture))
        stack.enter_context(patch.object(engine, "_step", observe))
        for layer in engine.model.layers:
            stack.enter_context(layer.attention.rope.register_forward_pre_hook(position))
        with trace:
            result = call(engine, v, ids, g)()
    assert requests[0].status is RequestStatus.FINISHED and engine._active is None
    assert not checks or torch.stack(checks).all()
    assert len(scores) == g and result.generated_token_ids == expected
    assert result.committed_length == p + g - 1 and result.stop_reason == "MAX_NEW_TOKENS"
    assert result.generated_count == g and result.prompt_length == p
    expect = [range(p)] + [range(i, i+1) for i in range(p, p+g-1)]
    assert ranges == [r for r in expect for _ in engine.model.layers]
    counts = check_dispatch(name, trace, g)
    assert [c["length"] for c in trace.calls] == (
        [] if name == "sdpa" else [r.stop for r in expect for _ in engine.model.layers])
    assert trace.scalar == dict(A=1+2*g, control=1+2*g, B=2+g, C=1+g, D=2)[v], trace.scalar
    assert trace.final == int(v in "CD"), trace.final
    scores = torch.cat(scores)
    full = metrics(scores, ref)
    same = metrics(scores, baseline if baseline is not None else scores)
    emit(path=name, variant=v, p=p, g=g, scalar=trace.scalar, final=trace.final, full=full,
         same=same, calls=counts, sdpa=trace.sdpa, prefill=1, decode=g-1,
         committed=result.committed_length, history_checks=len(checks))
    return scores


def boundaries(e, v):
    ids = tokens(3)
    opts = {} if v == "A" else dict(variant=v)
    for bad in (ids-9999, ids*0+CFG.vocab_size, ids.float(), ids.cpu(), ids[0],
                ids.expand(2, -1), ids[:, :0]):
        with reject((TypeError, ValueError)):
            call(e, v, bad, 2)()
    with reject(RecoverableHostError):
        e.model(ids-9999)
    with reject(ValueError):
        e.generate(ids, max_new_tokens=2, capacity=3, **opts)
    if v != "A":
        with reject(NotImplementedError):
            e.generate(ids, max_new_tokens=2, eos_token_id=1, **opts)
    assert call(e, v, ids, 0)().generated_count == 0
    foreign = RequestState("other", CFG, 5, DEVICE)
    with reject(RuntimeError):
        e._step(ids, foreign)
    with torch.cuda.stream(torch.cuda.Stream()), reject(RuntimeError):
        e.model.forward_cached(ids, foreign)
    before = call(e, v, ids, 3)()
    for exc, state in ((RecoverableHostError, RequestStatus.READY), (RuntimeError, RequestStatus.FAILED)):
        seen = []

        def fail(module, args):
            if e._active.committed_length:
                seen.append(e._active)
                raise exc("decode fault")

        with e.model.layers[1].register_forward_pre_hook(fail), reject(exc):
            call(e, v, ids, 3)()
        assert seen[0].status is state and seen[0].committed_length == 3 and not seen[0].active
        assert e._active is None and call(e, v, ids, 3)() == before


def validate(paths):
    models = [r["A"].model for r in paths.values()]
    params = [x for m in models for x in (*m.parameters(), *m.buffers())]
    originals = [x.clone() for x in params]
    for name, variants in paths.items():
        for v, engine in variants.items():
            boundaries(engine, v)
        emit(boundaries=name)
    for p, g in ((1, 1), (2048, 1), (512, 16), *CASES):
        ids = tokens(p)
        expected, ref = greedy_reference(models[0], ids, g)
        ref = torch.cat(ref)
        for name, variants in paths.items():
            baseline = None
            for v, engine in variants.items():
                scores = inspect_run(engine, v, ids, g, name, expected, ref, baseline)
                if v == "A":
                    baseline = scores
            assert call(variants["A"], "A", ids, g)().generated_token_ids == expected
    assert all(torch.equal(a, b) for a, b in zip(originals, params))
    emit(status="PASS", parameters_buffers=len(params))


def timeline(paths):
    ids = tokens(1792)
    stream = torch.cuda.current_stream()
    for variants in paths.values():
        for v in "ABCD":
            call(variants[v], v, ids, 16)()
    stream.synchronize()
    torch.cuda.profiler.start()
    for name, variants in paths.items():
        for v in "ABCD":
            e = variants[v]
            step = e._step
            index = 0

            def mark(*args):
                nonlocal index
                with torch.cuda.nvtx.range(f"step_{index}"):
                    index += 1
                    return step(*args)

            with patch.object(e, "_step", mark), torch.cuda.nvtx.range(f"run_{name}_{v}"):
                call(e, v, ids, 16)()
            stream.synchronize()
    torch.cuda.profiler.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "timeline"))
    mode = parser.parse_args().mode
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode(), torch.autocast("cuda", enabled=False):
        {"validate": validate, "timeline": timeline}[mode](setup())
