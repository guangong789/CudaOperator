"""D3 Eager CUDA acceptance. Launch each suite in a fresh process from the repo root."""
import argparse
import json
import platform
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch

from .backends import NativeCachedAttention, SDPAAttention
from .engine import InferenceEngine
from .model import DecoderModel
from .runtime import RequestState, RequestStatus
from .validate_engine import greedy_reference
from .validate_native_cached import CFG, DEVICE, Trace, metrics, tokens
from .validate_primitives import ATOL, RTOL, SEED, cpu64

MATRIX = ((1, 32), (17, 64), (31, 128), (127, 64), (511, 64), (1024, 32), (1984, 64))


def build_models():
    full = DecoderModel(CFG, SDPAAttention()).to(DEVICE).eval()
    models = {"sdpa": full}
    for splits in (None, 3, 8, 32):
        backend = NativeCachedAttention(decode_algorithm="c1_v2" if splits is None else "split_kv",
                                        num_splits=splits)
        model = DecoderModel(CFG, backend).to(DEVICE).eval()
        model.load_state_dict(full.state_dict())
        models["c1" if splits is None else f"s{splits}"] = model
    return models


@torch.no_grad()
def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("fixed", "greedy", "failures", "memory", "variable"))
    suite = parser.parse_args().suite
    root = Path(__file__).resolve().parents[2] / "out/integrations/inference/m073d3"
    dest = root / (suite + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    root.mkdir(parents=True, exist_ok=True)
    print(dest)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    stream = torch.cuda.Stream(device=DEVICE)
    assert stream != torch.cuda.default_stream()
    report = dict(suite=suite, command=f"{sys.executable} -B -m {__spec__.name} {suite}",
                  seed=SEED, atol=ATOL, rtol=RTOL, torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
                  python=platform.python_version(), config=asdict(CFG), stream=stream.cuda_stream,
                  tf32=False, autocast=False, grad=False, status="FAIL")
    try:
        with torch.cuda.stream(stream), torch.autocast("cuda", enabled=False):
            if suite in ("memory", "variable"):
                from . import validate_request_memory
                validate_request_memory.run(report, suite == "variable")
            elif suite == "failures":
                from . import validate_native_failures
                models = build_models()
                validate_native_failures.run(report, models["s32"], models["sdpa"])
            elif suite == "greedy":
                greedy(report, build_models())
            else:
                fixed(report, build_models())
        stream.synchronize()
        report["status"] = "PASS"
        print(suite, "PASS")
    finally:
        dest.write_text(json.dumps(report, indent=2, default=str, allow_nan=False))


def request_for(name, model, capacity):
    count = model.cached_workspace_numel(DEVICE, decode=True)
    w = torch.empty(count, device=DEVICE) if count else None
    return RequestState(name, CFG, capacity, DEVICE, workspace=w)


def matched_history(models, source, token):
    """Copy the same committed prefix in tests only. Vary invalid tails independently."""
    p = source.committed_length
    outputs = {}
    for name, model in models.items():
        for value in (-10000., 10000.):
            req = request_for(name, model, source._cache.capacity)
            req._cache._storage.fill_(value)
            ctx = req.begin_append(p)
            for i in range(CFG.num_layers):
                req.write(ctx, i, *source.prefix(i))
            req.commit(ctx)
            actual = model.forward_cached(token, req)
            if name in outputs:
                assert torch.equal(outputs[name], actual)
            outputs[name] = actual
    return outputs


def summarize(rows):
    # Every step here compares one last-position logits vector of the same size.
    worst = max(rows, key=lambda r: r["max_abs"])
    return dict(steps=len(rows), max_abs=worst["max_abs"], mean_abs=sum(
        r["mean_abs"] for r in rows) / len(rows), worst=[worst["prompt"], worst["step"]],
        **{k: sum(r[k] for r in rows) for k in ("violations", "nan", "inf")})


def fixed(report, models):
    rows = report["teacher_forced"] = []
    storage = report["storage"] = []
    report["logits_shape"] = [1, 1, CFG.vocab_size]
    for p, steps in MATRIX:
        ids = tokens(p + steps)
        # One full reference per history, shared by all five cached executions.
        full = [cpu64(models["sdpa"](ids[:, :n], last_token_only=True))
                for n in range(p, p + steps + 1)]
        cached = []
        for index, (name, model) in enumerate(models.items()):
            cap = min(CFG.max_position_embeddings, p + steps + 7)
            req = request_for(name, model, cap)
            kv, w = req._cache._storage, req._workspace
            kv.fill_(10000. if index % 2 else -10000.)
            shadow = torch.empty_like(kv)
            info = dict(path=name, prompt=p, capacity=cap, kv=kv.data_ptr(),
                        workspace=w.data_ptr() if w is not None else None,
                        elements=w.numel() if w is not None else 0, appends=[])
            storage.append(info)
            q_lengths, positions, borrows = [], [], []
            borrow = req.borrow_workspace

            def inspect(ctx):
                scratch = borrow(ctx)
                assert scratch is w
                borrows.append(len(ctx.written_layers) - 1)
                return scratch

            with ExitStack() as stack:
                stack.enter_context(patch.object(req, "borrow_workspace", inspect))
                for layer in model.layers:
                    stack.enter_context(layer.attention.qkv.register_forward_pre_hook(
                        lambda mod, args: q_lengths.append(args[0].size(1))))
                    stack.enter_context(layer.attention.rope.register_forward_pre_hook(
                        lambda mod, args: positions.append(args[2])))
                for step in range(steps + 1):
                    end, start = p + step, req.committed_length
                    assert start == (end - 1 if step else 0)
                    q_lengths.clear()
                    positions.clear()
                    borrows.clear()
                    out = model.forward_cached(ids[:, start:end], req, last_token_only=True)
                    assert req.status is RequestStatus.READY and req.committed_length == end
                    assert q_lengths == [end - start] * CFG.num_layers
                    assert positions == [range(start, end)] * CFG.num_layers
                    assert borrows == (list(range(CFG.num_layers)) if step else [])
                    assert req._cache._storage.data_ptr() == info["kv"]
                    if w is not None:
                        assert w.data_ptr() == info["workspace"] and w.numel() == info["elements"]
                    # Preserve only each newly written interval in an independent history oracle.
                    assert torch.equal(kv[..., :start, :], shadow[..., :start, :])
                    shadow[..., start:end, :].copy_(kv[..., start:end, :])
                    info["appends"].append(dict(start=start, end=end, projected=q_lengths.copy(),
                                                borrowed=borrows.copy()))
                    if name == "sdpa":
                        cached.append(cpu64(out))
                    row = dict(path=name, prompt=p, step=step, end=end, **metrics(out, full[step]))
                    row["vs_cached"] = metrics(out, cached[step])
                    rows.append(row)
            print(name, p, steps, "last", row["max_abs"], "capacity", cap)
            if p == 127 and name == "sdpa":
                # Use another token after all recorded appends to avoid perturbing the audit hooks.
                extra = tokens(p + steps + 1)[:, -1:]
                shared = matched_history(models, req, extra)
                report["matched"] = {key: dict(vs_sdpa=metrics(y, shared["sdpa"]),
                                               vs_c1=metrics(y, shared["c1"])) for key, y in shared.items()}
            if p == 127:
                new = model.forward_cached(extra, req)
                report["matched"][name]["own_vs_shared"] = metrics(new, shared[name])
            req.finish()
    report["summary"] = {}
    for name in models:
        subset = [r for r in rows if r["path"] == name]
        report["summary"][name] = {stage: summarize([r for r in subset if bool(r["step"]) == decode])
                                   for stage, decode in (("prefill", False), ("decode", True))}
    print(report["summary"])


def decision(reference, actual):
    ref, x = cpu64(reference).flatten(), cpu64(actual).flatten()
    first, second = ref.topk(2).values.tolist()
    margin = first - second
    epsilon = (x - ref).abs().max().item()
    same = ref.argmax().item() == x.argmax().item()
    guaranteed = margin > 2 * epsilon
    assert not guaranteed or same
    ratio = margin / (2 * epsilon) if epsilon else ("infinite" if margin else "undefined")
    return dict(margin=margin, epsilon=epsilon, ratio=ratio, guaranteed=guaranteed,
                same=same, ref_id=int(ref.argmax()), actual_id=int(x.argmax()))


def near_ties():
    rows = []
    for ref, actual, same in [([1, 0], [0.75, 0.25], True), ([1, .75], [.75, 1], False),
                              ([1, .75], [1.25, .5], True), ([1, 1], [1, 1], True)]:
        a, b = (torch.tensor(x, device=DEVICE, dtype=torch.float32) for x in (ref, actual))
        row = decision(a, b)
        assert row["same"] == same and row["ref_id"] == a.argmax().item() == 0
        assert row["actual_id"] == b.argmax().item()
        rows.append(dict(reference=ref, actual=actual, **row))
    return rows


def greedy(report, models):
    report["near_ties"] = near_ties()
    runs = report["runs"] = []
    engines = {name: InferenceEngine(model) for name, model in models.items()}
    for p, budget in ((1, 8), (31, 0), (31, 16), (2048, 1), (2047, 2), (2046, 3), (1984, 65)):
        prompt = tokens(p)
        expected, scores = greedy_reference(models["sdpa"], prompt, budget)
        for name, engine in engines.items():
            steps, trace = [], Trace(engine)
            step = engine._step

            def record(ids, request):
                logits = step(ids, request)
                steps.append((ids.size(1), request.committed_length, cpu64(logits)))
                return logits

            capacity = max(1, p + budget - 1)
            with patch.object(engine, "_step", record), trace:
                result = engine.generate(prompt, max_new_tokens=budget, capacity=capacity)
            g = result.generated_count
            assert result.stop_reason == "MAX_NEW_TOKENS" and len(steps) == g == budget
            assert result.committed_length == (p + g - 1 if g else 0)
            counts = check_dispatch(name, trace, g)
            comparisons = []
            for i, (length, committed, logits) in enumerate(steps):
                assert length == (1 if i else p) and committed == p+i
                if result.generated_token_ids[:i] != expected[:i]:
                    break
                row = decision(scores[i], logits)
                assert row["actual_id"] == result.generated_token_ids[i]
                torch.testing.assert_close(logits, scores[i], atol=ATOL, rtol=RTOL)
                comparisons.append(row)
            runs.append(dict(path=name, prompt=p, budget=budget, expected=expected, **asdict(result),
                             count=g, prefill=sum(c == p and end == p for c, end, _ in steps),
                             decode=sum(end > p for _, end, _ in steps), operators=counts,
                             calls=trace.calls, steps=comparisons))
            print(name, p, budget, counts, "matches", result.generated_token_ids == expected)
    report["margin_summary"] = {}
    for name in models:
        rows = [step for run in runs if run["path"] == name for step in run["steps"]]
        ratios = [r["ratio"] for r in rows if isinstance(r["ratio"], float)]
        report["margin_summary"][name] = dict(steps=len(rows), same=sum(r["same"] for r in rows),
            sufficient=sum(r["guaranteed"] for r in rows), min_margin=min(r["margin"] for r in rows),
            max_epsilon=max(r["epsilon"] for r in rows), zero_error=len(rows)-len(ratios),
            min_finite_ratio=min(ratios, default=None))
    print(report["margin_summary"])
    report["eos"] = controlled_eos(engines)
    assert all(run["generated_token_ids"] == run["expected"] for run in runs)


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


def controlled_eos(engines):
    # Script only the selector inputs. These artificial scores never enter the margin statistics.
    rows = []
    for name, engine in engines.items():
        for script, budget in (((0,), 4), ((3, 5, 0), 6), ((3, 0), 2)):
            forced = iter(script)
            lengths = []

            def control(module, args, logits):
                lengths.append(engine._active.active.append_length)
                scores = torch.full_like(logits, -1)
                scores[..., next(forced)] = 1
                return scores

            trace = Trace(engine)
            with engine.model.io.lm_head.register_forward_hook(control), trace:
                result = engine.generate(tokens(17), max_new_tokens=budget, eos_token_id=0)
            g = result.generated_count
            assert result.generated_token_ids == script and result.stop_reason == "EOS"
            assert result.committed_length == 16 + g and lengths == [17] + [1] * (g-1)
            rows.append(dict(path=name, budget=budget, **asdict(result), count=g, input_lengths=lengths,
                             operators=check_dispatch(name, trace, g)))
    return rows


if __name__ == "__main__":
    main()
