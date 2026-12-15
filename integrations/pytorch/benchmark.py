"""Paired host timings. Run again with --calibration PATH to reuse selected batch sizes."""
import argparse
import hashlib
import json
import math
import os
import platform
import statistics as stats
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import get_clock_info, perf_counter_ns as clock

import torch

if __package__:
    from .correctness import ATOL, RTOL, SEED, make_inputs, metrics, reference_attention
    from .load_extension import BUILD, load_extension
else:
    from correctness import ATOL, RTOL, SEED, make_inputs, metrics, reference_attention
    from load_extension import BUILD, load_extension


SHAPES = [(1, 1, 16, 64), (1, 2, 64, 64), (2, 4, 256, 64), (4, 8, 1024, 64)]
SIZES = (1, 5, 10, 20, 50, 100, 200)
PAIRS = 120
WARMUP = 40


def submission(fn, args, sync, count):
    sync()
    start = clock()
    for _ in range(count):
        fn(*args)  # Discard each return immediately on both paths.
    elapsed = clock() - start
    sync()
    return elapsed


def completion(fn, args, sync, count):
    assert count == 1
    sync()
    start = clock()
    fn(*args)
    sync()
    return clock() - start


def describe(values):
    median = stats.median(values)
    return dict(median=median, mean=stats.fmean(values), min=min(values), max=max(values),
                p95=sorted(values)[math.ceil(0.95 * len(values)) - 1],
                stddev=stats.pstdev(values), mad=stats.median(abs(x - median) for x in values))


def paired(paths, args, sync, measure, count, pairs):
    # Keep raw integers in ns. Every array index refers to the same adjacent pair.
    raw = {"A": [], "B": []}
    for i in range(pairs):
        for key in ("AB" if i % 2 == 0 else "BA"):
            raw[key].append(measure(paths[key], args, sync, count))
    a, b = raw["A"], raw["B"]
    delta = [(y - x) / count for x, y in zip(a, b)]
    relative = [100 * (y - x) / x for x, y in zip(a, b)]
    return dict(calls_per_sample=count, pairs=pairs, raw_total_ns=raw,
                ns_per_call={key: describe([x / count for x in xs]) for key, xs in raw.items()},
                paired_delta_ns=delta, paired_pct=relative, delta_stats_ns=describe(delta),
                pct_stats=describe(relative), ab_median_delta_ns=stats.median(delta[::2]),
                ba_median_delta_ns=stats.median(delta[1::2]))


def calibrate(paths, args, sync):
    # More repeats on small shapes. Large batches at N=1024 enqueue substantial work.
    pairs = 6 if args[0].size(2) == 1024 else 16
    scan = {n: paired(paths, args, sync, submission, n, pairs) for n in SIZES}

    def median(n, path):
        return scan[n]["ns_per_call"][path]["median"]

    # Mark rises relative to smaller batches. These are signals, not a diagnosis.
    rises = {n: [p for p in paths if median(n, p) > 1.25 * min(
        median(m, p) for m in SIZES if m < n)] for n in SIZES[1:]}
    # Prefer the first short plateau shared by both paths. No plateau -> isolated calls.
    selected = 1
    for n, nxt in ((5, 10), (10, 20)):
        if not any(rises[m] for m in rises if m <= nxt) and all(
            abs(median(nxt, p) / median(n, p) - 1) <= 0.20 for p in paths
        ):
            selected = n
            break
    return dict(scan=scan, rises=rises, selected=selected)


def controls():
    timer = []
    loops = {n: [] for n in SIZES}
    for _ in range(PAIRS):
        start = clock()
        timer.append(clock() - start)
        for n in SIZES:
            start = clock()
            for _ in range(n):
                pass
            loops[n].append(clock() - start)
    return dict(timer_ns=timer, timer_stats_ns=describe(timer), loop_total_ns=loops,
                loop_ns_per_iteration={n: describe([t / n for t in xs]) for n, xs in loops.items()})


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def snapshot():
    fields = ("index,name,driver_version,temperature.gpu,clocks.current.sm,"
              "clocks.current.memory,power.draw,power.limit,memory.used,memory.total,utilization.gpu")
    return dict(utc=datetime.now(timezone.utc).isoformat(),
                gpu=command("nvidia-smi", "--query-gpu=" + fields, "--format=csv"))


def regression(paths, sync):
    # First call includes already-initialized CUDA, loaded extension and prepared inputs.
    inputs = make_inputs((1, 2, 33, 64), "random", SEED)
    checks = []
    for causal in (False, True):
        args = (*inputs, causal)
        for key, fn in paths.items():
            sync()
            start = clock()
            out = fn(*args)
            submitted = clock()
            sync()
            done = clock()
            check = metrics(out, reference_attention(*args, torch.float64))
            checks.append(dict(path=key, causal=causal, submission_ns=submitted - start,
                               completion_ns=done - start, fp64=check))
            if check["status"] != "PASS":
                raise RuntimeError(f"Correctness regression: {checks[-1]}")
    return checks


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, help="Previous run JSON with matching workloads")
    source = parser.parse_args().calibration
    previous = json.loads(source.read_text()) if source else None
    if os.getenv("CUDA_LAUNCH_BLOCKING", "0") != "0":
        raise RuntimeError("Submission measurement requires CUDA_LAUNCH_BLOCKING unset or 0")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    native = load_extension()
    paths = {"A": native.flash_attention, "B": torch.ops.cudaoperator.flash_attention}
    stream = torch.cuda.current_stream()
    sync = stream.synchronize
    directory = BUILD / "benchmark"
    directory.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = directory / (stamp + ".json")
    workloads = []
    report = dict(
        utc=stamp, pid=os.getpid(), python=sys.version, executable=sys.executable,
        platform=platform.platform(), cpu=next(line for line in Path("/proc/cpuinfo").read_text()
                                              .splitlines() if line.startswith("model name")),
        torch=torch.__version__, cuda=torch.version.cuda, abi=torch.compiled_with_cxx11_abi(),
        device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
        stream=stream.cuda_stream, grad=torch.is_grad_enabled(), tf32=torch.backends.cuda.matmul.allow_tf32,
        autocast=torch.is_autocast_enabled("cuda"), dtype="float32", layout="contiguous BHND",
        launch_blocking=os.getenv("CUDA_LAUNCH_BLOCKING"), seed=SEED, atol=ATOL, rtol=RTOL,
        compiler=command("c++", "--version").splitlines()[0], nvcc=command("nvcc", "--version"),
        build_ninja=(BUILD / "build.ninja").read_text(), extension=native.__file__,
        binary_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        clock=vars(get_clock_info("perf_counter")), order="even pairs AB, odd BA (0-based)",
        paths={"A": "native.flash_attention", "B": "torch.ops.cudaoperator.flash_attention"},
        output="discard each timed return immediately", pairs=PAIRS, warmup_per_path=WARMUP,
        stats="nearest-rank P95, population stddev, median absolute deviation, no trimming",
        delta="B-A per call, paired percent=100*(B-A)/A", calibration_source=str(source.resolve()) if source else None,
        calibration_rule="first 5/10 or 10/20 within 20% on both paths, no rise >25% over prior minimum; else 1",
        controls=controls(), before=snapshot(), workloads=workloads,
    )
    if previous and previous["binary_sha256"] != report["binary_sha256"]:
        raise ValueError("Calibration used a different extension binary")
    report["precheck"] = regression(paths, sync)
    # One input triple per shape. Both paths and both causal modes share these tensors.
    runs = []
    for index, shape in enumerate(SHAPES):
        inputs = make_inputs(shape, "random", SEED + index)
        for causal in (False, True):
            args = (*inputs, causal)
            w = dict(shape=shape, causal=causal, seed=SEED + index)
            workloads.append(w)
            runs.append((w, args))
            w["warmup"] = paired(paths, args, sync, completion, 1, WARMUP)
            if previous:
                old = previous["workloads"][len(workloads) - 1]
                if old["shape"] != list(shape) or old["causal"] != causal or old["seed"] != w["seed"]:
                    raise ValueError("Calibration workload mismatch")
                w["batch"] = old["batch"]
            else:
                w["calibration"] = calibrate(paths, args, sync)
                w["batch"] = w["calibration"]["selected"]
            print(shape, causal, "submission batch", w["batch"], flush=True)

    report["before_formal"] = snapshot()
    for w, args in runs:
        # Refresh after calibration and telemetry, outside steady-state statistics.
        w["refresh"] = paired(paths, args, sync, submission, 1, WARMUP)
        w["submission"] = paired(paths, args, sync, submission, w["batch"], PAIRS)
        w["completion"] = paired(paths, args, sync, completion, 1, PAIRS)
    report["after_formal"] = snapshot()
    report["postcheck"] = regression(paths, sync)
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(dest)


if __name__ == "__main__":
    with torch.autocast("cuda", enabled=False):
        main()
