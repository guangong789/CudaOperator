"""D2 CUDA Eager acceptance. Run with python -m integrations.inference.tests.validate_native_cached."""
import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch

from ..backends import NativeCachedAttention, SDPAAttention
from ..engine import InferenceEngine
from ..model import DecoderModel
from ..runtime import RecoverableHostError, RequestState, RequestStatus
from ...testing.inference_support import CFG, DEVICE, SIZE, greedy_reference, metrics, reject, tokens
from ...testing.numerical import ATOL, RTOL, SEED
from ...testing.dispatcher_trace import Trace


def numerical(models, rows):
    # Fixed input tokens keep all implementations on the same history.
    baseline = models["sdpa"]
    for p in (1, 17, 31, 63, 1024):
        ids = tokens(p + 3)
        requests = {}
        for name, model in models.items():
            n = model.cached_workspace_numel(DEVICE, decode=True)
            w = torch.empty(n, device=DEVICE) if n else None
            requests[name] = RequestState(name, CFG, p + 8, DEVICE, workspace=w)
        for step in range(4):
            end = p + step
            full = baseline(ids[:, :end], last_token_only=bool(step))
            for name, model in models.items():
                req = requests[name]
                actual = model.forward_cached(ids[:, req.committed_length:end], req)
                assert req.committed_length == end and req.status is RequestStatus.READY
                rows.append(dict(path=name, prompt=p, step=step, **metrics(actual, full)))
    # Exercise inherited square native attention as well.
    ids = tokens(33)
    return metrics(models["split32"](ids), baseline(ids))


def generation(models, report):
    prompt = tokens(31)
    expected, scores = greedy_reference(models["sdpa"], prompt, 4)
    report["full_tokens"] = expected
    engines = {name: InferenceEngine(model) for name, model in models.items()}
    retained = []
    for name, budget, eos in (("sdpa", 4, None), ("c1", 4, None), ("split32", 0, None),
                              ("split32", 1, None), ("split32", 4, expected[0]),
                              ("split32", 4, None), ("split3", 4, None)):
        engine = engines[name]
        trace = Trace(engine)
        steps = []
        step = engine._step

        def record(ids, request):
            before = request.committed_length
            logits = step(ids, request)
            steps.append((before, ids.size(1), request.committed_length, logits))
            return logits

        with ExitStack() as stack:
            create = stack.enter_context(patch("integrations.inference.engine.RequestState",
                                               wraps=RequestState))
            stack.enter_context(patch.object(engine, "_step", record))
            if name == "split32" and budget == 4 and eos is None:
                trace.hooks(stack)
            with trace, torch.inference_mode():
                result = engine.generate(prompt, max_new_tokens=budget, eos_token_id=eos, capacity=64)
        g = 1 if eos is not None else budget
        assert create.call_count == int(budget > 0)
        assert len(steps) == result.generated_count == g
        assert result.generated_token_ids == expected[:g]
        assert result.stop_reason == ("EOS" if eos is not None else "MAX_NEW_TOKENS")
        assert result.committed_length == (30 + g if g else 0)
        needed = name.startswith("split") and budget > 1
        assert len(trace.allocations) == int(needed), trace.allocations
        if needed:
            w = create.call_args.kwargs["workspace"]
            assert not w.is_inference() and w.numel() == SIZE
            assert trace.allocations[0]["ptr"] == w.data_ptr() and not trace.allocations[0]["hot"]
            assert all(not torch._C._is_alias_of(w, other) for other in retained)
            retained.append(w)  # Avoid mistaking allocator reuse for shared live storage.
        elif budget:
            assert create.call_args.kwargs["workspace"] is None
        checks = []
        for i, (before, length, end, logits) in enumerate(steps):
            assert (before, length, end) == ((30+i, 1, 31+i) if i else (0, 31, 31))
            top = logits.flatten().topk(2).values
            checks.append(dict(start=before, tokens=length, end=end, margin=(top[0]-top[1]).item(),
                               **metrics(logits, scores[i])))
        counts = Counter(c["op"] for c in trace.calls)
        if name == "sdpa":
            assert not trace.calls and trace.sdpa > 0
        else:
            assert trace.sdpa == 0 and len(trace.calls) == CFG.num_layers * g
            for j, call in enumerate(trace.calls):
                i, layer = divmod(j, CFG.num_layers)
                op = "cached_prefill" if not i else "cached_decode" if name == "c1" else "split_kv_decode"
                assert (call["op"], call["layer"], call["length"]) == (op, layer, 31+i)
                assert call["q_len"] == (1 if i else 31)
                if op == "split_kv_decode":
                    assert call["ws"] == w.data_ptr() and call["splits"] == int(name[5:])
        report["generation"].append(dict(path=name, budget=budget, eos=eos, result=asdict(result),
                                         steps=checks, counts=counts, calls=trace.calls, sdpa=trace.sdpa,
                                         workspace_allocations=trace.allocations, layout=trace.layout))
        print(name, budget, result, counts, "allocations", len(trace.allocations))


def boundaries(model, baseline):
    ids = tokens(6)
    for algorithm, s in (("auto", None), ("c1_v2", 2), ("split_kv", None),
                         ("split_kv", True), ("split_kv", 1), ("split_kv", 33)):
        with reject(ValueError):
            NativeCachedAttention(decode_algorithm=algorithm, num_splits=s)
    backend = model.layers[0].attention.backend
    assert backend.workspace_numel(replace(CFG, num_heads=2, num_kv_heads=2, hidden_size=128)) == 4224
    with reject(ValueError):
        backend.check_cached(CFG, torch.device("cpu"))
    with reject(ValueError):
        backend.check_cached(replace(CFG, head_dim=32, hidden_size=128), DEVICE)
    with torch.inference_mode():
        inference = torch.empty(SIZE, device=DEVICE)
    for bad in (inference, torch.empty(SIZE), torch.empty(SIZE, device=DEVICE, dtype=torch.float64),
                torch.empty((1, SIZE), device=DEVICE), torch.empty(SIZE*2, device=DEVICE)[::2],
                torch.empty(SIZE, device=DEVICE, requires_grad=True)):
        with reject((TypeError, ValueError)):
            RequestState("bad", CFG, 6, DEVICE, workspace=bad)
    rejected = []
    for w in (None, torch.empty(SIZE-1, device=DEVICE)):
        req = RequestState("limited", CFG, 6, DEVICE, workspace=w)
        actual = model.forward_cached(ids[:, :1], req)
        metrics(actual, baseline(ids[:, :1]))
        with patch.object(req, "begin_append", wraps=req.begin_append) as begin, \
                patch.object(req, "write", wraps=req.write) as write, reject(ValueError) as error:
            model.forward_cached(ids[:, 1:2], req)
        begin.assert_not_called()
        write.assert_not_called()
        assert req.status is RequestStatus.READY and req.committed_length == 1 and req.active is None
        rejected.append(dict(error=str(error.exception), status=req.status.name,
                             committed=req.committed_length, begin=begin.call_count, writes=write.call_count))

    w = torch.empty(SIZE, device=DEVICE)
    req = RequestState("retry", CFG, 6, DEVICE, workspace=w)
    other = RequestState("other", CFG, 6, DEVICE)
    old, foreign = req.begin_append(1), other.begin_append(1)
    req.abort(old)
    ctx = req.begin_append(1)
    for invalid in (old, foreign):
        with reject(RuntimeError):
            req.borrow_workspace(invalid)
    with torch.cuda.stream(torch.cuda.default_stream()), reject(RuntimeError):
        req.borrow_workspace(ctx)
    with ThreadPoolExecutor(1) as pool, reject(RuntimeError):
        pool.submit(req.borrow_workspace, ctx).result()
    assert req.borrow_workspace(ctx) is w
    req.abort(ctx)
    other.abort(foreign)

    def interrupt(*args):
        raise RecoverableHostError("after second layer")

    model.forward_cached(ids[:, :5], req)
    # Version deltas are diagnostic only. The runtime never uses them for validity.
    before = w._version
    with model.layers[1].register_forward_hook(interrupt), reject(RecoverableHostError):
        model.forward_cached(ids[:, 5:], req)
    assert req.status is RequestStatus.READY and req.committed_length == 5
    assert w._version == before + 2
    retry = model.forward_cached(ids[:, 5:], req)
    assert w._version == before + 6 and req.committed_length == 6
    result = metrics(retry, baseline(ids, last_token_only=True))

    engine = InferenceEngine(model)
    with patch.object(backend, "check_cached", side_effect=ValueError("preflight")), reject(ValueError):
        engine.generate(ids, max_new_tokens=2)
    assert engine._active is None
    with patch("integrations.inference.engine.RequestState", side_effect=RuntimeError("injection")), \
            reject(RuntimeError):
        engine.generate(ids, max_new_tokens=2)
    assert engine._active is None
    trace = Trace(engine)
    with trace:
        engine.generate(ids[:, :1], max_new_tokens=2)
    assert [c["op"] for c in trace.calls] == ["cached_prefill"]*4 + ["split_kv_decode"]*4
    return dict(preflight=rejected, retry=result, singleton=trace.calls)


@torch.no_grad()
def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Parent of the timestamped run directory")
    root = (parser.parse_args().output or Path(__file__).resolve().parents[3] / "out/integrations/inference/m073d2") / stamp
    root.mkdir(parents=True)
    print(root)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream(device=DEVICE)
    report = dict(seed=SEED, atol=ATOL, rtol=RTOL, torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), stream=stream.cuda_stream,
                  numerical=[], generation=[], status="FAIL")
    try:
        with torch.cuda.stream(stream), torch.autocast("cuda", enabled=False):
            assert stream != torch.cuda.default_stream()
            models = {"sdpa": DecoderModel(CFG, SDPAAttention()).to(DEVICE).eval()}
            for name, algorithm, s in (("c1", "c1_v2", None), ("split3", "split_kv", 3),
                                       ("split32", "split_kv", 32)):
                backend = NativeCachedAttention(decode_algorithm=algorithm, num_splits=s)
                model = DecoderModel(CFG, backend).to(DEVICE).eval()
                model.load_state_dict(models["sdpa"].state_dict())
                models[name] = model
            report["square"] = numerical(models, report["numerical"])
            generation(models, report)
            report["boundaries"] = boundaries(models["split32"], models["sdpa"])
        stream.synchronize()
        report["status"] = "PASS"
        print("Worst", max(report["numerical"], key=lambda r: r["max_abs"]))
        print("Native cached integration PASS")
    finally:
        (root / "results.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
