"""M05-E. Run normally, then in a fresh process with --repeat."""
import argparse
import json
import os
import sys
import warnings
from contextlib import nullcontext
from datetime import datetime, timezone
from functools import partial
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

if __package__:
    from . import device_benchmark as dev
else:
    import device_benchmark as dev

host = dev.host
BATCH = {64: 20, 256: 10, 1024: 5, 2048: 3}
BACKENDS = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION}
OPS = {"math": "aten::_scaled_dot_product_attention_math",
       "efficient": "aten::_scaled_dot_product_efficient_attention",
       "flash": "aten::_scaled_dot_product_flash_attention",
       "cudnn": "aten::_scaled_dot_product_cudnn_attention"}


def select(name):
    return sdpa_kernel(BACKENDS[name]) if name in BACKENDS else nullcontext()


def check(name, fn, q, ref, sync):
    info = {}
    if name == "v2":
        y = fn()
        sync()
    else:
        with select(name), warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            try:
                with torch.autograd.profiler.profile(use_cuda=False) as prof:
                    y = fn()
                sync()
            except RuntimeError as exc:
                return dict(status="Unsupported", reason=str(exc),
                            warnings=[str(w.message) for w in messages])
            info["warnings"] = [str(w.message) for w in messages]
        keys = sorted({e.name for e in prof.function_events if "attention" in e.name})
        found = [backend for backend, op in OPS.items() if op in keys]
        info.update(ops=keys, observed=found)
        if len(found) != 1 or (name != "auto" and found != [name]):
            return dict(**info, status="Unsupported", reason="Backend not confirmed")
    info.update(shape=list(y.shape), dtype=str(y.dtype), device=str(y.device))
    if (y.shape, y.dtype, y.device) != (q.shape, q.dtype, q.device):
        return dict(**info, status="FAIL", reason="Output metadata mismatch")
    return dict(**info, **host.metrics(y, ref))


def memory(fn, sync):
    sync()
    torch.cuda.empty_cache()
    for _ in range(dev.WARMUP):
        fn()
    sync()
    a, r = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    output = fn()  # Keep exactly one output alive through peak collection.
    sync()
    pa, pr = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    return dict(allocated=a, reserved=r, peak_allocated=pa, peak_reserved=pr,
                delta_allocated=pa-a, delta_reserved=pr-r, output_bytes=output.nbytes)


def run_case(n, causal, stream):
    shape = (1, 4, n, 64)
    inputs = host.make_inputs(shape, "random", host.SEED)
    sync = stream.synchronize
    ref = host.reference_attention(*inputs, causal, torch.float64)
    sdpa = partial(scaled_dot_product_attention, *inputs, dropout_p=0.0,
                   is_causal=causal, scale=0.125)
    v2 = partial(torch.ops.cudaoperator.flash_attention, *inputs, causal)
    paths = dict(v2=v2, math=sdpa, efficient=sdpa, auto=sdpa)
    checks = {p: check(p, f, inputs[0], ref, sync) for p, f in paths.items()}
    calls = {p: f for p, f in paths.items() if p != "auto" and checks[p]["status"] == "PASS"}
    k = BATCH[n]
    result = dict(shape=shape, causal=causal, k=k, checks=checks, memory_bytes={})
    if not calls:
        return result
    for name, fn in calls.items():
        with select(name):
            result["memory_bytes"][name] = memory(fn, sync)
    batches = {p: dev.ordinary(f, (), k) for p, f in calls.items()}
    event = dev.event_timer(stream)
    for name, fn in calls.items():
        with select(name):
            for _ in range(dev.WARMUP):
                fn()
            batches[name]()
            sync()
    orders = list(permutations(calls))
    result["orders"] = orders
    for mode, count in (("event", k), ("e2e", 1)):
        raw = {p: [] for p in calls}
        for i in range(dev.SAMPLES):
            for name in orders[i % len(orders)]:
                with select(name):
                    if mode == "event":
                        elapsed = event(batches[name])
                    else:
                        fn = calls[name]
                        sync()
                        start = perf_counter_ns()
                        output = fn()
                        sync()
                        elapsed = (perf_counter_ns() - start) / 1000
                        del output
                raw[name].append(elapsed)
        result[mode] = {p: dev.distribution(v, count) for p, v in raw.items()}
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="Repeat N=2048 and 64 in reverse order")
    repeat = parser.parse_args().repeat
    if os.getenv("CUDA_LAUNCH_BLOCKING", "0") != "0":
        raise RuntimeError("Disable CUDA_LAUNCH_BLOCKING")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    module = host.load_extension()
    stream = torch.cuda.current_stream()
    root = host.BUILD / "m05e"
    root.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = root / f"{stamp}.json"
    report = dict(utc=stamp, pid=os.getpid(), repeat=repeat, python=sys.version,
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  extension_sha256=dev.sha(module.__file__), script_sha256=dev.sha(Path(__file__)),
                  build=(host.BUILD / "build.ninja").read_text(), before=host.snapshot(),
                  stream=stream.cuda_stream, seed=host.SEED, atol=host.ATOL, rtol=host.RTOL,
                  tf32=torch.backends.cuda.matmul.allow_tf32, autocast=torch.is_autocast_enabled("cuda"),
                  grad=torch.is_grad_enabled(), scale=0.125, dropout=0, samples=dev.SAMPLES,
                  warmup="20 per memory test, then 20 + K per path before timing",
                  sampling="cycle all permutations per mode, nearest rank p95, raw microseconds per round",
                  cases=[])
    print(dest)
    for n in ([2048, 64] if repeat else BATCH):
        for causal in ((True, False) if repeat else (False, True)):
            row = run_case(n, causal, stream)
            report["cases"].append(row)
            print(n, causal, {p: c["status"] for p, c in row["checks"].items()},
                  row["checks"]["auto"].get("observed"))
            dest.write_text(json.dumps(report, indent=2, allow_nan=False))
    report["after"] = host.snapshot()
    dest.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    with torch.autocast("cuda", enabled=False):
        main()
