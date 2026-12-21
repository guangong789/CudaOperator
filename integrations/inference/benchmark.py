"""M07.4 Eager inference pilot. Use --help for workload selection."""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass
from functools import partial
from itertools import permutations
from time import perf_counter_ns as clock
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .backends import NativeCachedAttention, SDPAAttention
from .benchmark_timing import events, execute, summarize
from .engine import InferenceEngine
from .model import DecoderModel
from .runtime import RequestState, RequestStatus
from .validate_engine import greedy_reference
from .validate_native_cached import CFG, DEVICE, SIZE, Trace, metrics, tokens
from .validate_primitives import ATOL, RTOL
from ..pytorch.load_extension import BUILD, load_extension


@dataclass(frozen=True)
class Case:
    level: str
    prompt: int
    budget: int = 0

    @property
    def length(self):
        if self.level == "decode":
            return self.prompt + 1
        return self.prompt + max(0, self.budget - 1)


def engines():
    sdpa = DecoderModel(CFG, SDPAAttention()).to(DEVICE).eval()
    paths = {"sdpa": InferenceEngine(sdpa)}
    for name, algo, splits in (("c1", "c1_v2", None), ("s32", "split_kv", 32)):
        backend = NativeCachedAttention(decode_algorithm=algo, num_splits=splits)
        model = DecoderModel(CFG, backend).to(DEVICE).eval()
        model.load_state_dict(sdpa.state_dict())
        for a, b in zip(model.buffers(), sdpa.buffers(), strict=True):
            assert torch.equal(a, b)  # RoPE buffers are non-persistent.
        paths[name] = InferenceEngine(model)
    return paths


def prepare(engine, case, ids, capacity):
    """One fresh request per model measurement. No rewinds or synthetic history."""
    if case.level == "engine":
        return None, partial(engine.generate, ids, max_new_tokens=case.budget, capacity=capacity)
    model = engine.model
    decode = case.level == "decode"
    n = model.cached_workspace_numel(DEVICE, decode=decode)
    with torch.inference_mode(False):
        w = torch.empty(n, device=DEVICE) if n else None
    req = RequestState("pilot", CFG, capacity, DEVICE, workspace=w)
    if decode:
        model.forward_cached(ids[:, :-1], req, last_token_only=True)
        ids = ids[:, -1:]
    assert req.committed_length == (case.prompt if decode else 0)
    return req, partial(model.forward_cached, ids, req, last_token_only=True)


def check_result(req, case, out):
    if req is None:
        assert out.stop_reason == "MAX_NEW_TOKENS" and out.generated_count == case.budget
        assert out.committed_length == case.length
    else:
        assert req.status is RequestStatus.READY and req.committed_length == case.length
        assert out.shape == (1, 1, CFG.vocab_size)
        req.finish()


def preflight(paths, case, ids, capacity):
    full = paths["sdpa"].model
    if case.budget:
        expected, scores = greedy_reference(full, ids, case.budget)
    else:
        scores = [full(ids, last_token_only=True)]
    results = {}
    for name, engine in paths.items():
        req, call = prepare(engine, case, ids, capacity)
        trace = Trace(engine if req is None else SimpleNamespace(_active=req))
        projected, logits = [], []
        with ExitStack() as stack:
            for layer in engine.model.layers:
                stack.enter_context(layer.attention.qkv.register_forward_pre_hook(
                    lambda m, xs: projected.append(xs[0].size(1))))
            stack.enter_context(engine.model.io.lm_head.register_forward_hook(
                lambda m, xs, y: logits.append(y)))
            with trace:
                out = call()
        check_result(req, case, out)
        if case.budget:
            assert out.generated_token_ids == expected and engine._active is None
            # Run again without hooks, checking fresh-request isolation.
            assert call() == out
        queries = [1] if case.level == "decode" else [case.prompt] + [1]*(case.budget-1)
        assert projected == [q for q in queries for _ in range(CFG.num_layers)]
        errors = [metrics(y, ref) for y, ref in zip(logits, scores, strict=True)]
        if name == "sdpa":
            assert trace.sdpa and not trace.calls
        else:
            assert not trace.sdpa and len(trace.calls) == len(projected)
            scratch = set()
            for j, op in enumerate(trace.calls):
                step, layer = divmod(j, CFG.num_layers)
                length = case.length if case.level == "decode" else case.prompt + step
                route = "cached_prefill" if queries[step] == length else (
                    "cached_decode" if name == "c1" else "split_kv_decode")
                assert (op["op"], op["layer"], op["length"], op["q_len"]) == (
                    route, layer, length, queries[step])
                if route == "split_kv_decode":
                    assert op["splits"] == 32 and op["ws"]
                    scratch.add(op["ws"])
            needs = name == "s32" and (case.level == "decode" or case.budget > 1)
            assert len(scratch) == int(needs)
            if req is None:
                assert len(trace.allocations) == int(needs)
                if needs:
                    assert trace.allocations[0]["ptr"] in scratch and not trace.allocations[0]["hot"]
            elif needs:
                assert req._workspace.numel() == SIZE and req._workspace.data_ptr() in scratch
        results[name] = dict(errors=errors, projected=projected, calls=trace.calls,
                             sdpa_ops=trace.sdpa, allocations=trace.allocations,
                             generated=asdict(out) if case.budget else None)
    return results


def sample(engine, case, ids, capacity, stream, pair, mode):
    req, call = prepare(engine, case, ids, capacity)
    start, stop = pair
    ready = []
    original = torch.Tensor.item

    def timed_item(tensor, *args, **kwargs):
        value = original(tensor, *args, **kwargs)
        ready.append((clock(), value))
        return value

    # Patch only for diagnostic calls in this single-threaded process.
    scope = patch.object(torch.Tensor, "item", timed_item) if mode == "tokens" else nullcontext()
    with scope:
        stream.synchronize()
        if mode == "event":
            start.record(stream)
            out = call()
            stop.record(stream)
            stop.synchronize()
            values = dict(event_ms=start.elapsed_time(stop))
        else:
            t0 = clock()
            out = call()
            returned = clock()
            stream.synchronize()
            completed = clock()
            values = dict(api_ms=(returned-t0)/1e6, completed_ms=(completed-t0)/1e6)
    check_result(req, case, out)
    row = dict(mode=mode, values=values)
    if mode == "wall" and case.budget:
        values["tokens_per_second"] = out.generated_count * 1e9 / (returned-t0)
    if mode == "tokens":
        assert tuple(v for _, v in ready) == out.generated_token_ids
        ts = [t for t, _ in ready]
        row["ready_ns_from_start"] = [t-t0 for t in ts]
        row["itl_ms"] = [(b-a)/1e6 for a, b in zip(ts, ts[1:])]
        values.update(ttft_ms=(ts[0]-t0)/1e6, finish_ms=(returned-ts[-1])/1e6)
        if len(ts) > 1:
            values["tpot_ms"] = (ts[-1]-ts[0]) / (len(ts)-1) / 1e6
    return row


def pilot(args, stream, report):
    cases = ([Case("prefill", p) for p in args.prefill] +
             [Case("decode", n-1) for n in args.decode] +
             [Case("engine", p, g) for p, g in args.generation])
    if not cases or args.capacity > CFG.max_position_embeddings or any(
            c.prompt < 1 or c.length > args.capacity or (c.level == "engine" and c.budget < 1)
            for c in cases):
        raise ValueError("Check prompts, decode lengths, generation budgets and capacity")
    load_extension()
    paths = engines()
    report.update(config=asdict(CFG), extension=BUILD, splits=dict(sdpa=None, c1=None, s32=32),
                  atol=ATOL, rtol=RTOL, execution="Eager, one non-default stream, fixed capacity",
                  methods=dict(wall="API return and through stream sync, no events",
                               event="separate single call between stream timestamps",
                               tokens="separate Tensor.item return stamps inside generate"))
    groups = report["groups"] = []
    inputs = [tokens(c.prompt if c.budget else c.length) for c in cases]
    for case, ids in zip(cases, inputs):
        checks = preflight(paths, case, ids, args.capacity)
        groups.append(dict(**asdict(case), kv_len=case.length, checks=checks, rows=[]))
        print("preflight", case, flush=True)
    pair = events(stream)
    orders = list(permutations(paths))
    for case, ids, group in zip(cases, inputs, groups):
        modes = ["wall", "event"] + (["tokens"] if case.budget else [])
        start = clock()
        for i in range(-args.warmup, args.samples):
            for name in orders[i % len(orders)]:
                for mode in (modes if i % 2 == 0 else reversed(modes)):
                    row = sample(paths[name], case, ids, args.capacity, stream, pair, mode)
                    if i >= 0:
                        group["rows"].append(dict(path=name, iteration=i, **row))
        group["elapsed_s_with_setup"] = (clock()-start)/1e9
        group["summary"] = {}
        for name in paths:
            rows = [r for r in group["rows"] if r["path"] == name]
            summary = {m: summarize([r["values"] for r in rows if r["mode"] == m]) for m in modes}
            if case.budget:
                plain, diag = [[r["values"]["api_ms"] for r in rows if r["mode"] == m]
                               for m in ("wall", "tokens")]
                summary["paired"] = summarize([dict(delta_ms=y-x) for x, y in zip(plain, diag)])
            group["summary"][name] = summary
        print(case, "seconds including preparation", group["elapsed_s_with_setup"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", type=int, nargs="*", default=[31, 512])
    parser.add_argument("--decode", type=int, nargs="*", default=[32, 512, 2048],
                        help="Final visible KV lengths including the new token")
    parser.add_argument("--generation", nargs="*", metavar="P:G",
                        type=lambda x: tuple(map(int, x.split(":"))), default=[(31, 1), (31, 16), (512, 16)])
    parser.add_argument("--capacity", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=12)
    execute(parser.parse_args(), pilot)
