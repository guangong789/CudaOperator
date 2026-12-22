"""M07.4-A.1 isolated measurement controls. Use one fresh process per suite."""
import argparse
import json
import sys
from functools import partial
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns as clock, sleep
from unittest.mock import patch

import torch

from ...testing.model_fixtures import engines
from .benchmark import Case, prepare, check_result, preflight, sample
from ...testing.numerical import SEED
from ...tools.environment import snapshot, command
from .benchmark_timing import events
from ...testing.inference_support import metrics, tokens, SIZE
from ...pytorch.load_extension import load_extension

CAP = 2048


def timeline(paths, stream, report, dest):
    from torch.profiler import profile, record_function, ProfilerActivity
    case = Case("decode", 2047)
    ids = tokens(CAP)
    report["checks"] = preflight(paths, case, ids, CAP)
    report["kineto"] = torch.profiler.kineto_available()
    report["activities"] = [str(a) for a in torch.profiler.supported_activities()]
    for i in range(6):
        for key in ("c1", "s32"):
            req, fn = prepare(paths[key], case, ids, CAP)
            stream.synchronize()
            start = clock()
            out = fn()
            stream.synchronize()
            elapsed = clock()-start
            check_result(req, case, out)
            report["rows"].append(dict(path=key, warmup=i < 3, plain_us=elapsed/1e3))
    # All histories ready before entering the profiler. No Python model hooks.
    calls = [(k, *prepare(paths[k], case, ids, CAP)) for k in ("c1", "s32", "s32", "c1")]
    stream.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for i, (key, req, fn) in enumerate(calls):
            tag = f"target_{i}_{key}"
            with record_function(tag):
                start = clock()
                out = fn()
                returned = clock()
                stream.synchronize()
                stop = clock()
            check_result(req, case, out)
            report["rows"].append(dict(tag=tag, api_us=(returned-start)/1e3, completed_us=(stop-start)/1e3))
    prof.export_chrome_trace(str(dest/"trace.json"))
    (dest/"cpu.txt").write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=80))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["nsys", "timeline", "prefill", "decode", "overlap"])
    parser.add_argument("--prompts", type=int, nargs="+", default=[31, 512])
    parser.add_argument("--sizes", type=int, nargs=3, default=[1024, 2048, 3072])
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--dest", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Enable assertions")
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    stream = torch.cuda.Stream()
    report = dict(argv=sys.argv, git=command("git", "rev-parse", "HEAD"), torch=torch.__version__,
                  cuda=torch.version.cuda, seed=SEED, capacity=CAP, stream=stream.cuda_stream,
                  inference=True, fp32=True, tf32=False, rows=[], status="FAIL")
    try:
        if args.suite != "overlap":
            load_extension()
        with torch.cuda.stream(stream), torch.inference_mode(), torch.autocast("cuda", enabled=False):
            report["before"] = snapshot()
            if args.suite == "nsys":
                nsys_target(engines(), stream, report)
            elif args.suite == "timeline":
                timeline(engines(), stream, report, dest)
            elif args.suite == "prefill":
                prefill(engines(), stream, report, args.prompts)
            elif args.suite == "decode":
                decode(engines(), stream, report, args.inputs)
            else:
                overlap(stream, report, args.sizes)
            stream.synchronize()
        report["after"] = snapshot()
        report["status"] = "PASS"
    finally:
        (dest/"results.json").write_text(json.dumps(report, default=str, allow_nan=False, indent=2))
    print(dest, len(report["rows"]), report["status"])


def nsys_target(paths, stream, report):
    ids = tokens(CAP)
    case = Case("decode", CAP-1)
    report["checks"] = preflight(paths, case, ids, CAP)
    calls = [(k, *prepare(paths[k], case, ids, CAP)) for k in ("c1", "s32", "s32", "c1")*2]
    stream.synchronize()
    torch.cuda.profiler.start()
    for i, (key, req, fn) in enumerate(calls):
        tag = f"target_{i}_{key}"
        with torch.cuda.nvtx.range(tag):
            start = clock()
            out = fn()
            returned = clock()
            stream.synchronize()
            end = clock()
        check_result(req, case, out)
        report["rows"].append(dict(tag=tag, api_us=(returned-start)/1e3, completed_us=(end-start)/1e3))
    torch.cuda.profiler.stop()


def prefill(paths, stream, report, prompts):
    pair = events(stream)
    cases = {"A": None, "B": 1, "C": 1}
    orders = list(permutations(cases))
    backends = list(permutations(paths))
    inputs = {p: tokens(p) for p in prompts}
    report["checks"] = {f"{p}-{kind}": preflight(paths, case, ids, CAP)
                        for p, ids in inputs.items()
                        for kind, case in [("A", Case("prefill", p)), ("B", Case("engine", p, 1))]}
    for i in range(-12, 36):
        for p in (prompts if i % 2 else reversed(prompts)):
            for key in backends[i % 6]:
                engine = paths[key]
                for tag in orders[(i+list(paths).index(key)) % 6]:
                    case = Case("prefill", p) if tag == "A" else Case("engine", p, 1)
                    for mode in (("wall", "event") if i % 2 else ("event", "wall")):
                        if tag == "C":
                            values = nested(engine, case, inputs[p], stream, pair, mode)
                        else:
                            values = sample(engine, case, inputs[p], CAP, stream, pair, mode)["values"]
                        report["rows"].append(dict(round=i, p=p, path=key, case=tag, mode=mode,
                                                   end_ns=clock(), **{k[:-3]+"_us": v*1000
                                                   for k,v in values.items() if k.endswith("_ms")}))


def nested(engine, case, ids, stream, pair, mode):
    forward = engine.model.forward_cached
    stamps = []

    def record(*args, **kwargs):
        t = clock()
        out = forward(*args, **kwargs)
        stamps.append((t, clock()))
        return out

    _, fn = prepare(engine, case, ids, CAP)
    a, b = pair
    with patch.object(engine.model, "forward_cached", record):
        stream.synchronize()
        if mode == "event":
            a.record(stream)
        start = clock()
        out = fn()
        returned = clock()
        if mode == "event":
            b.record(stream)
            b.synchronize()
        else:
            stream.synchronize()
        done = clock()
    check_result(None, case, out)
    (u, v), = stamps
    assert start <= u <= v <= returned
    if mode == "event":
        return dict(event_ms=a.elapsed_time(b))
    return dict(api_ms=(returned-start)/1e6, completed_ms=(done-start)/1e6,
                before_ms=(u-start)/1e6, forward_ms=(v-u)/1e6, after_ms=(returned-v)/1e6)


def dispatcher(length, inputs, stream, pair, report):
    # The native driver exported its actual FP32 input buffers in Q, K, V order.
    data = torch.from_file(str(inputs / f"{length}.bin"), size=256*(1+2*CAP), dtype=torch.float32)
    cpu = [x.reshape(1, 4, -1, 64) for x in data.split([256, 256*CAP, 256*CAP])]
    q, k, v = (x.cuda() for x in cpu)
    a, b, c = (x.double() for x in cpu)
    ref = ((a @ b[:, :, :length].transpose(-1, -2))/8).softmax(-1) @ c[:, :, :length]
    ops = torch.ops.cudaoperator
    with torch.inference_mode(False):
        w = torch.empty(SIZE, device="cuda")
    fns = {"c1": partial(ops.cached_decode.default, q, k, v, length),
           "s32": partial(ops.split_kv_decode.default, q, k, v, w, length, 32)}
    report["checks"][f"ops{length}"] = {name: metrics(fn(), ref) for name, fn in fns.items()}
    start, end = pair
    for i in range(-10, 32):
        for key in (fns if i % 2 else reversed(fns)):
            fn = fns[key]
            for mode in (("wall", "event", "batch") if (i//2)%2 else ("batch", "event", "wall")):
                stream.synchronize()
                if mode == "wall":
                    t = clock()
                    y = fn()
                    returned = clock()
                    stream.synchronize()
                    elapsed = dict(api_us=(returned-t)/1e3, completed_us=(clock()-t)/1e3)
                    del y
                else:
                    n = 32 if mode == "batch" else 1
                    start.record(stream)
                    if n == 1:
                        y = fn()
                    else:
                        for _ in range(n):
                            fn()
                    end.record(stream)
                    end.synchronize()
                    elapsed = dict(event_us=start.elapsed_time(end)*1000/n)
                    if n == 1:
                        del y
                report["rows"].append(dict(level="dispatcher", round=i, length=length, path=key,
                                           mode=mode, end_ns=clock(), **elapsed))


def decode(paths, stream, report, inputs):
    pair = events(stream)
    report["checks"] = {}
    for length in (32, 512, 2048):
        dispatcher(length, inputs, stream, pair, report)
        case = Case("decode", length-1)
        ids = tokens(length)
        report["checks"][f"model{length}"] = preflight(paths, case, ids, CAP)
        for i in range(-10, 32):
            for key in (("c1", "s32") if i%2 else ("s32", "c1")):
                for mode in (("wall", "event") if (i//2)%2 else ("event", "wall")):
                    values = sample(paths[key], case, ids, CAP, stream, pair, mode)["values"]
                    report["rows"].append(dict(level="model", round=i, length=length, path=key,
                                               mode=mode, end_ns=clock(),
                                               **{k[:-3]+"_us": v*1000 for k,v in values.items()}))
        report[str(length)] = snapshot()


def overlap(stream, report, sizes):
    def gemm(n):
        a, b = (torch.randn(n, n, device="cuda") for _ in range(2))
        return partial(torch.mm, a, b, out=torch.empty_like(a))

    first = {n: gemm(n) for n in sizes}
    second = gemm(1024)
    a, mid, b = events(stream, 3)
    cases = ("g", "h", "async0", "sync0", "async", "sync")
    report["delay_ms"] = 2.4
    for i in range(-6, 24):
        for n in list(permutations(first))[i % 6]:
            for case in cases[i % 6:] + cases[:i % 6]:
                stream.synchronize()
                t = clock()
                a.record(stream)
                if case != "h":
                    first[n]()
                mid.record(stream)
                if case.startswith("sync"):
                    mid.synchronize()
                delay = 0
                if case in ("sync", "async"):
                    t0 = clock()
                    sleep(report["delay_ms"]/1000)
                    delay = (clock()-t0)/1e3
                if case != "g":
                    second()
                b.record(stream)
                b.synchronize()
                host = (clock()-t)/1e3
                report["rows"].append(dict(round=i, n=n, case=case, d=delay, host=host,
                                           first=a.elapsed_time(mid)*1000,
                                           elapsed=a.elapsed_time(b)*1000))


if __name__ == "__main__":
    main()
