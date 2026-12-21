"""Shared sampling helpers and a standalone CUDA Event submission-gap control."""
import argparse
import json
import platform
import statistics as stats
import sys
from datetime import datetime, timezone
from time import perf_counter_ns as clock, sleep

import torch

from ..pytorch.benchmark import command, snapshot
from ..pytorch.load_extension import ROOT
from .validate_primitives import SEED


def summarize(rows):
    result = {}
    for key in rows[0]:
        xs = [r[key] for r in rows]
        m = stats.median(xs)
        q = stats.quantiles(xs, n=100, method="inclusive")
        result[key] = dict(n=len(xs), median=m, mean=stats.mean(xs), min=min(xs), max=max(xs),
                           p25=q[24], p75=q[74], p95=q[94] if len(xs) >= 30 else None,
                           mad=stats.median(abs(x-m) for x in xs))
    return result


def events(stream, n=2):
    pair = [torch.cuda.Event(enable_timing=True) for _ in range(n)]
    for event in pair:
        event.record(stream)
    pair[-1].synchronize()
    return pair


def execute(args, run):
    if not __debug__ or args.samples < 2 or args.warmup < 1:
        raise ValueError("Enable assertions, warm up at least once and collect >=2 samples")
    root = ROOT / "out/integrations/inference/m074a"
    dest = root / (run.__name__ + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    dest.mkdir(parents=True)
    print(dest, flush=True)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    stream = torch.cuda.Stream(device=0)
    report = dict(args=vars(args), argv=sys.argv, git=command("git", "rev-parse", "HEAD"),
                  python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
                  nvcc=command("nvcc", "--version"), gcc=command("g++", "-dumpfullversion"),
                  ninja=command("ninja", "--version"), platform=platform.platform(),
                  seed=SEED, stream=stream.cuda_stream, fp32=True, tf32=False, inference=True,
                  autocast=False, before=snapshot(), status="FAIL")
    try:
        with torch.cuda.stream(stream), torch.inference_mode(), torch.autocast("cuda", enabled=False):
            run(args, stream, report)
        stream.synchronize()
        report["after"] = snapshot()
        report["status"] = "PASS"
    finally:
        (dest / "results.json").write_text(json.dumps(report, indent=2, default=str, allow_nan=False))
    print("PASS")


def gap(args, stream, report):
    # Two independent preallocated GEMMs. Mid is a marker, never a per-kernel barrier in A/B.
    a, b, c, d = [torch.randn(2048, 2048, device="cuda") for _ in range(4)]
    x, y = torch.empty_like(a), torch.empty_like(c)
    start, mid, end = events(stream, 3)
    cases = [("single", 0), ("A", 0)] + [(case, ms) for ms in (0, 1, 5, 10) for case in "BC"]
    report.update(work="2048 square FP32 mm, separate inputs and outputs",
                  methods="single=first only, A=pair, B=delay, C=sync mid then delay. Host through end sync.")
    rows = report["rows"] = []
    for i in range(-args.warmup, args.samples):
        k = i % len(cases)
        for case, ms in cases[k:] + cases[:k]:
            stream.synchronize()
            t = clock()
            start.record(stream)
            torch.mm(a, b, out=x)
            mid.record(stream)
            if case == "C":
                mid.synchronize()
            delay = 0
            if ms:
                t0 = clock()
                sleep(ms / 1000)
                delay = (clock() - t0) / 1e6
            if case != "single":
                torch.mm(c, d, out=y)
            end.record(stream)
            end.synchronize()
            wall = (clock() - t) / 1e6
            if i >= 0:
                rows.append(dict(case=case, target_ms=ms, iteration=i,
                                 values=dict(host_ms=wall, event_ms=start.elapsed_time(end),
                                             first_ms=start.elapsed_time(mid), delay_ms=delay)))
    report["summary"] = {f"{case}{ms}": summarize([r["values"] for r in rows
                         if (r["case"], r["target_ms"]) == (case, ms)]) for case, ms in cases}
    assert torch.isfinite(x).all() and torch.isfinite(y).all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    execute(parser.parse_args(), gap)
