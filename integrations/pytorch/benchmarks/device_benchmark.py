"""M05-D.1. Run after building bm_flash_attention in out/integrations/pytorch/m05d/native."""
import argparse
import hashlib
import json
import math
import os
import platform
import re
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from ...tools.environment import source_hashes
from . import benchmark as host

ROOT = host.BUILD / "m05d"
NATIVE = ROOT / "native" / "bm_flash_attention"
K = 20  # Same as ITER in bm_flash_attention.cu
WARMUP = 20
SAMPLES = 30


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distribution(rounds, k):
    if not all(math.isfinite(x) and x > 0 for x in rounds):
        raise ValueError(f"Invalid timing samples {rounds}")
    return dict(raw_round_us=rounds, round_us=host.describe(rounds),
                per_op_us=host.describe([x / k for x in rounds]))


def event_timer(stream):
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    # PyTorch creates the underlying events lazily on first record.
    start.record(stream)
    stop.record(stream)
    stop.synchronize()

    def measure(fn):
        stream.synchronize()
        start.record(stream)
        fn()
        stop.record(stream)
        stop.synchronize()
        return start.elapsed_time(stop) * 1000  # ms -> us

    return measure


def ordinary(fn, args, k):
    # Retain the last output only. Capture runs this same sequence once.
    def run():
        for _ in range(k):
            output = fn(*args)
        return output

    return run


def interleave(functions, timer, k, samples=SAMPLES):
    names = list(functions)
    raw = {name: [] for name in names}
    for i in range(samples):
        for name in (names if i % 2 == 0 else names[::-1]):
            raw[name].append(timer(functions[name]))
    return {name: distribution(values, k) for name, values in raw.items()}


def native_block(row):
    b, h, n, d = row["shape"]
    mode = "causal" if row["causal"] else "non_causal"
    text = host.command(str(NATIVE), "--benchmark", "--version", "v2", "--mode", mode,
                        "--batch", str(b), "--heads", str(h), "--seq-len", str(n),
                        "--head-dim", str(d), "--warmup", str(WARMUP))
    row["native_logs"].append(text)
    if ("Baseline: flash_attention_v2" not in text or
            f"warmup={WARMUP} batches=5 iterations/batch={K}" not in text):
        raise RuntimeError(text)
    samples = json.loads(re.search(r"samples_ms=(\[.*?\])", text)[1])
    if len(samples) != 5:
        raise ValueError(text)
    return [x * 1000 * K for x in samples]  # Native reports ms/op.


def device_suite(report, paths, stream):
    report.update(native_sha256=sha(NATIVE), k=K,
                  native_build=json.loads((NATIVE.parent / "compile_commands.json").read_text()),
                  inputs="FP32 uniform [-1,1), seed 2026. Native drand48 and PyTorch CUDA RNG differ.",
                  order="3 native processes, paired Direct/Dispatcher AB BA, 3 native processes",
                  ownership="Native preallocated, PyTorch empty_like on each call",
                  warmup="20 per path before scan and formal, 20 per native process")
    event = event_timer(stream)
    report["empty_events"] = distribution([event(lambda: None) for _ in range(SAMPLES)], 1)
    for shape in host.SHAPES:
        generator = torch.Generator(device="cuda").manual_seed(host.SEED)
        inputs = tuple(torch.empty(shape, device="cuda", dtype=torch.float32)
                       .uniform_(-1, 1, generator=generator) for _ in range(3))
        for causal in (False, True):
            args = (*inputs, causal)
            row = dict(shape=shape, causal=causal, native_logs=[], scan={})
            report["cases"].append(row)
            for fn in paths.values():
                ordinary(fn, args, WARMUP)()
            stream.synchronize()
            large = shape[2] == 1024
            for k in ((1, 5, 10, 20) if large else (1, 5, 10, 20, 50, 100)):
                calls = {name: ordinary(fn, args, k) for name, fn in paths.items()}
                row["scan"][k] = interleave(calls, event, k, 4 if large else 10)
            samples = []
            for _ in range(3):
                samples.extend(native_block(row))
            for fn in paths.values():
                ordinary(fn, args, WARMUP)()
            stream.synchronize()
            calls = {name: ordinary(fn, args, K) for name, fn in paths.items()}
            row["formal"] = interleave(calls, event, K)
            for _ in range(3):
                samples.extend(native_block(row))
            row["formal"]["native"] = distribution(samples, K)
            print(shape, causal, {n: round(s["per_op_us"]["median"], 3)
                                  for n, s in row["formal"].items()}, flush=True)


@torch.no_grad()
def execute(suite, **options):
    if os.environ.get("CUDA_LAUNCH_BLOCKING", "0") != "0":
        raise RuntimeError("Unset CUDA_LAUNCH_BLOCKING for asynchronous timing")
    torch.manual_seed(host.SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    module = host.load_extension()
    paths = dict(direct=module.flash_attention, dispatcher=torch.ops.cudaoperator.flash_attention)
    stream = torch.cuda.current_stream()
    ROOT.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = ROOT / f"{suite.__name__}_{stamp}.json"
    print(dest, flush=True)
    report = dict(pid=os.getpid(), utc=stamp, platform=platform.platform(), python=sys.version,
                  executable=sys.executable, torch=torch.__version__, cuda=torch.version.cuda,
                  compiler=host.command("c++", "--version").splitlines()[0], nvcc=host.command("nvcc", "--version"),
                  gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
                  extension=module.__file__, extension_sha256=sha(module.__file__),
                  scripts=source_hashes(),
                  build_ninja=(host.BUILD / "build.ninja").read_text(), stream=stream.cuda_stream,
                  precision="FP32 BHND D64", tf32=torch.backends.cuda.matmul.allow_tf32,
                  autocast=torch.is_autocast_enabled("cuda"), grad=torch.is_grad_enabled(),
                  seed=host.SEED, atol=host.ATOL, rtol=host.RTOL, samples=SAMPLES,
                  stats="us per round and batch mean us/op, nearest rank p95, population stddev, no trimming",
                  cases=[], before=host.snapshot())
    try:
        report["precheck"] = host.regression(paths, stream.synchronize)
        suite(report, paths, stream, **options)
        report["postcheck"] = host.regression(paths, stream.synchronize)
        report["after"] = host.snapshot()
    except Exception:
        report["exception"] = traceback.format_exc()
        raise
    finally:
        dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with torch.autocast("cuda", enabled=False):
        execute(device_suite)
