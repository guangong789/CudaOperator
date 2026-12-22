"""Full M07.4-B matrix. Run each stage in a fresh process, with a new destination."""
import argparse
import hashlib
import json
import platform
import random
import sys
from dataclasses import asdict
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch

from .benchmark import Case, preflight, sample
from ...testing.inference_support import CFG, tokens
from ...testing.model_fixtures import engines
from ...testing.numerical import SEED
from ...tools.environment import command, snapshot
from .benchmark_timing import events
from .diagnose_inference import CAP, dispatcher
from ..runtime import RequestState
from ...pytorch.load_extension import load_extension

PREFILL = (1, 16, 31, 64, 128, 256, 512, 1024, 2048)
DECODE = (2, 16, 32, 64, 128, 256, 512, 1024, 1536, 2048)
SPECIAL = [(2048, 1), (31, 256), (1792, 256)]
GENERATION = [(p, g) for p in (1, 31, 128, 512, 1024, 1984) for g in (1, 16, 64)] + SPECIAL
WARMUP, SAMPLES = 10, 30


def cases(repeat):
    return ([Case("prefill", p) for p in ((31, 2048) if repeat else PREFILL)] +
            [Case("decode", l-1) for l in ((32, 512, 2048) if repeat else DECODE)] +
            [Case("engine", p, g) for p, g in ([(31, 16), *SPECIAL[1:]] if repeat else GENERATION)])


def validate(paths, case, ids):
    # Include SDPA in the per-forward length audit. A's Trace checks native layer views.
    committed = []
    commit = RequestState.commit

    def record(req, ctx):
        assert req.committed_length == ctx.start
        commit(req, ctx)
        assert req.committed_length == ctx.target_length
        committed.append(req.committed_length)

    with patch.object(RequestState, "commit", record):
        checks = preflight(paths, case, ids, CAP)
    if case.budget:
        expected = list(range(case.prompt, case.length + 1)) * 2
    else:
        expected = [case.prompt, case.length] if case.level == "decode" else [case.length]
    assert committed == expected * len(paths)
    return dict(checks=checks, commits=committed)


def run_matrix(dest, stream, report, repeat):
    paths = engines()
    matrix = cases(repeat)
    inputs = {c: tokens(c.prompt if c.budget else c.length) for c in matrix}
    report.update(config=asdict(CFG), samples=SAMPLES, warmup=WARMUP, splits=32,
                  methods="A sample(): separate wall, event, instrumented tokens. Repeat targets wall and ITL.",
                  checks_started=snapshot())
    with (dest/"preflight.jsonl").open("x") as f:
        for case, ids in inputs.items():
            print("check", case, flush=True)
            row = validate(paths, case, ids)
            print(json.dumps(dict(**asdict(case), **row), allow_nan=False), file=f, flush=True)
    print("Preflight PASS", len(matrix), flush=True)
    stream.synchronize()
    pair = events(stream)
    orders = list(permutations(paths))
    rng = random.Random(SEED + int(repeat))
    report["snapshots"] = []
    # Five blocks with six rounds each, changing workload order across blocks.
    # Per case/mode each block contains every permutation exactly once.
    with (dest/"samples.jsonl").open("x", buffering=1) as f:
        for block in range(5):
            rng.shuffle(matrix)
            for case in matrix:
                modes = ["wall"] if repeat else ["wall", "event"]
                if case.budget and (case.budget < 64 or block in (0, 4)):
                    modes.append("tokens")
                order = orders.copy()
                rng.shuffle(order)
                start = perf_counter_ns()
                for i in range(-WARMUP if not block else 0, 6):
                    iteration = block*6+i
                    # Keep each paired triplet close. Mode order is independent of backend order.
                    for mode in (modes if i % 2 else reversed(modes)):
                        for name in order[i % 6]:
                            row = sample(paths[name], case, inputs[case], CAP, stream, pair, mode)
                            end = perf_counter_ns()
                            v = row["values"]
                            if mode == "tokens":
                                assert len(row["itl_ms"]) == case.budget-1
                                assert abs(v["api_ms"]-v["ttft_ms"]-sum(row["itl_ms"])-v["finish_ms"]) < 1e-6
                            if mode == "wall" and case.level == "prefill":
                                v.update(prompt_per_s=1000*case.prompt/v["completed_ms"],
                                         ms_per_token=v["completed_ms"]/case.prompt)
                            print(json.dumps(dict(**asdict(case), kv_len=case.length, path=name,
                                                  iteration=iteration, block=block, end_ns=end, **row),
                                             allow_nan=False), file=f)
                print(block, case, round((perf_counter_ns()-start)/1e9, 2), flush=True)
                if (not report["snapshots"] or
                        perf_counter_ns()-report["snapshots"][-1]["ns"] > 45_000_000_000):
                    state = dict(block=block, ns=perf_counter_ns(), **snapshot())
                    report["snapshots"].append(state)
                    print(state, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["operators", "full", "repeat"])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    stream = torch.cuda.Stream(device=0)
    assert stream != torch.cuda.default_stream()
    sources = {f.relative_to(Path(__file__).parents[1]).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parents[1].rglob("*.py")}
    report = dict(argv=sys.argv, git=command("git", "rev-parse", "HEAD"), sha256=sources,
                  start=snapshot(), python=platform.python_version(), torch=torch.__version__,
                  cuda=torch.version.cuda, seed=SEED, capacity=CAP, stream=stream.cuda_stream,
                  inference=True, tf32=False, autocast=False, status="FAIL")
    try:
        load_extension()
        with torch.cuda.stream(stream), torch.inference_mode(), torch.autocast("cuda", enabled=False):
            if args.stage == "operators":
                report.update(rows=[], checks={})
                pair = events(stream)
                for length in (32, 512, 2048):
                    dispatcher(length, dest.parent, stream, pair, report)
            else:
                run_matrix(dest, stream, report, args.stage == "repeat")
            stream.synchronize()
        report["status"] = "PASS"
    finally:
        report["end"] = snapshot()
        (dest/"report.json").write_text(json.dumps(report, default=str, indent=2, allow_nan=False))
    print(args.stage, report["status"], flush=True)


if __name__ == "__main__":
    main()
