"""Run the FP32 Flash Attention V2 forward suite on a single CUDA device."""
import json
import sys
from collections import Counter
from datetime import datetime, timezone

import torch

# Support the documented direct script entry as well as python -m.
if not __package__:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from integrations.testing.attention_reference import QUERY_CHUNK, make_inputs, reference_attention
from integrations.testing.numerical import ATOL, RTOL, SEED, REL_FLOOR, metrics, summarize_reference
from integrations.pytorch.load_extension import BUILD, load_extension


SHAPES = [
    (1, 1, [1]),
    (1, 2, [15, 16, 17, 31, 32, 33]),
    (2, 4, [63, 64, 65, 67, 128, 256, 512]),
    (1, 2, [513, 1024, 2048]),
    (4, 8, [1024]),
]
STRESS = [
    "zeros", "constant", "small", "mixed_scale", "amplified", "high_scores",
    "growing_max", "fixed_max", "constant_v", "zero_q", "zero_k", "zero_v",
]


def cases():
    for b, h, lengths in SHAPES:
        for n in lengths:
            yield (b, h, n, 64), "random"
    for n in (33, 257):
        yield (2, 4, n, 64), "offset"
    for mode in STRESS:
        yield (1, 2, 67, 64), mode


def invariant(v, mode, causal):
    if v.size(-2) == 1 or mode in ("constant_v", "constant", "zeros", "zero_v"):
        return v
    if mode in ("zero_q", "zero_k"):
        if causal:
            count = torch.arange(1, v.size(-2) + 1, device=v.device)[:, None]
            return v.double().cumsum(dim=-2) / count
        return v.double().mean(dim=-2, keepdim=True).expand_as(v)


def run_case(case, direct, directory):
    shape, mode, causal = case["shape"], case["mode"], case["causal"]
    n = shape[2]
    inputs = make_inputs(shape, mode, case["seed"])
    case["storage_offsets"] = [x.storage_offset() for x in inputs]
    if mode == "offset" and not all(case["storage_offsets"]):
        raise ValueError("Expected nonzero storage offsets")
    if not all(x.is_contiguous() and torch.isfinite(x).all().item() for x in inputs):
        raise ValueError("Expected finite contiguous inputs")

    op = torch.ops.cudaoperator.flash_attention
    out = op(*inputs, causal)
    if out.shape != shape or out.dtype != torch.float32 or out.device != inputs[0].device:
        raise ValueError(f"Unexpected output {out.shape} {out.dtype} {out.device}")
    checks = case["checks"]

    def check(name, ref):
        checks[name] = metrics(out, ref)
        if checks[name]["status"] == "FAIL":
            path = directory / f"failure_{case['id']}_{name}.pt"
            torch.save(dict(q=inputs[0], k=inputs[1], v=inputs[2], actual=out,
                            reference=ref, causal=causal, seed=case["seed"]), path)
            checks[name]["sample"] = path.name

    check("fp32", reference_attention(*inputs, causal, torch.float32))
    if n <= 128 or mode == "offset" or n == 513:
        check("fp64", reference_attention(*inputs, causal, torch.float64))

    expected = invariant(inputs[2], mode, causal)
    if expected is not None:
        check("invariant", expected)
    if mode in ("growing_max", "fixed_max"):
        case["last_query_tile_mass"] = out[0, 0, -1, :3].tolist()

    if (mode == "random" and n in (33, 512, 2048)) or mode in (
        "offset", "growing_max", "fixed_max", "high_scores"
    ):
        check("direct", direct(*inputs, causal))
        for i in (2, 3):
            repeated = op(*inputs, causal)
            check(f"repeat_{i}", repeated)
            checks[f"repeat_{i}"]["changed_elements"] = (out != repeated).sum().item()
    case["status"] = "PASS" if all(m["status"] == "PASS" for m in checks.values()) else "FAIL"


@torch.no_grad()
def main():
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    directory = BUILD / "correctness" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True)
    native = load_extension()
    results = []
    report = dict(
        torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
        capability=torch.cuda.get_device_capability(), extension=native.__file__,
        seed=SEED, rtol=RTOL, atol=ATOL, relative_denominator_floor=REL_FLOOR,
        references={"fp32": "cuda", "fp64": "cpu"}, grad_enabled=torch.is_grad_enabled(),
        tf32=torch.backends.cuda.matmul.allow_tf32, query_chunk=QUERY_CHUNK,
        free_bytes_at_start=torch.cuda.mem_get_info()[0], cases=results,
    )
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast("cuda", enabled=False):
        report["autocast"] = torch.is_autocast_enabled("cuda")
        for index, (shape, mode) in enumerate(cases()):
            for causal in (False, True):
                case = dict(id=len(results), shape=shape, mode=mode, causal=causal,
                            seed=SEED + index, checks={})
                results.append(case)
                try:
                    run_case(case, native.flash_attention, directory)
                except Exception as exc:
                    case["status"] = "FAIL"
                    case["exception"] = f"{type(exc).__name__}: {exc}"
                if case["status"] != "PASS":
                    print(json.dumps(case), file=sys.stderr)
    report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    counts = Counter(case["status"] for case in results)
    report["summary"] = {status: counts[status] for status in ("PASS", "FAIL", "SKIP")}
    for name in ("fp32", "fp64"):
        report[name] = summarize_reference(results, name)
    path = directory / "results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)
    print(report["summary"])
    print("FP32", report["fp32"])
    print("FP64", report["fp64"])
    return int(report["summary"]["PASS"] != len(results))


if __name__ == "__main__":
    sys.exit(main())
