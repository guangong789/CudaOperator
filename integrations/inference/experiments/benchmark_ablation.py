"""Uninstrumented M07.4-C request timing. Run diagnostics in separate processes."""
import argparse
import json
import os
import platform
import random
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns as clock

import torch

from .ablation import CASES, FACTORS, ROOT_C, SEED, call, setup
from ...tools.environment import command, snapshot
from ...testing.inference_support import CFG, tokens


def run(stream, repeat, dest):
    paths = setup()
    names = ("c1", "s32") if repeat else tuple(paths)
    cases = list(CASES[-2:] if repeat else CASES)
    rng = random.Random(SEED + int(repeat))
    orders = {}
    calls = {}
    for case in cases:
        p, g = case
        ids = tokens(p)
        for name in names:
            order = list(permutations("ABCD"))
            rng.shuffle(order)
            orders[case, name] = order
            for v, engine in paths[name].items():
                calls[case, name, v] = call(engine, v, ids, g)
    info = dict(pid=os.getpid(), seed=SEED, order_seed=SEED+int(repeat), cases=cases, paths=names,
                factors=FACTORS, A="production", warmup=10, rounds=24, capacity=2048, eos=None,
                config=asdict(CFG), stream=stream.cuda_stream, torch=torch.__version__,
                tf32=torch.backends.cuda.matmul.allow_tf32, inference=torch.is_inference_mode_enabled(),
                autocast=torch.is_autocast_enabled(), cuda=torch.version.cuda, platform=platform.platform(),
                gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability(),
                python=platform.python_version(), git=command("git", "rev-parse", "HEAD"),
                before=snapshot())
    (dest/"config.json").write_text(json.dumps(info, default=str, indent=2))
    expected = {}
    last = clock()
    with (dest/"samples.jsonl").open("x", buffering=1) as samples, (
            dest/"monitor.jsonl").open("x", buffering=1) as monitor:
        for block in range(4):
            rng.shuffle(cases)
            for case in cases:
                p, g = case
                backends = list(permutations(names))
                backends *= 6 // len(backends)
                rng.shuffle(backends)
                for j in range(-10 if not block else 0, 6):
                    r = 6*block + j
                    for name in backends[j % 6]:
                        vs = list(orders[case, name][r])
                        if not repeat:
                            vs.insert((r + names.index(name)) % 5, "control")
                        for v in vs:
                            generate = calls[case, name, v]
                            stream.synchronize()
                            t = clock()
                            result = generate()
                            api = clock()
                            stream.synchronize()
                            done = clock()
                            assert result == expected.setdefault(case, result)
                            assert result.generated_count == g and result.committed_length == p+g-1
                            del result
                            row = dict(p=p, g=g, block=block, r=r, path=name, v=v, start=t,
                                       api_ms=(api-t)/1e6, completed_ms=(done-t)/1e6,
                                       tokens_s=g*1e9/(api-t))
                            print(json.dumps(row), file=samples)
                    if clock()-last > 45_000_000_000:
                        last = clock()
                        print(json.dumps(dict(ns=last, **snapshot())), file=monitor)
                    if j in (-1, 5):
                        print(block, case, r, round(clock()/1e9), flush=True)
        print(json.dumps(dict(ns=clock(), **snapshot())), file=monitor)
    print("PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("main", "repeat"))
    parser.add_argument("--output", type=Path, default=ROOT_C, help="Parent of the new mode directory")
    args = parser.parse_args()
    mode = args.mode
    dest = args.output / mode
    dest.mkdir(parents=True)
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode(), torch.autocast("cuda", enabled=False):
        run(torch.cuda.current_stream(), mode == "repeat", dest)
