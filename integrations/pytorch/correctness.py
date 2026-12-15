"""Run the FP32 Flash Attention V2 forward suite on a single CUDA device."""
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone

import torch

if __package__:
    from .load_extension import BUILD, load_extension
else:
    from load_extension import BUILD, load_extension


SEED = 2026
ATOL, RTOL = 1e-5, 1e-4
REL_FLOOR = 1e-12
QUERY_CHUNK = 128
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


def make_inputs(shape, mode, seed):
    b, h, n, d = shape
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def sample():
        size = (b + 1, h, n, d) if mode == "offset" else shape
        x = torch.randn(size, device="cuda", dtype=torch.float32, generator=generator)
        return x[1:] if mode == "offset" else x

    q, k, v = sample(), sample(), sample()
    if mode == "zeros":
        q.zero_()
        k.zero_()
        v.zero_()
    elif mode == "constant":
        q.fill_(0.5)
        k.fill_(-0.25)
        v.fill_(1.25)
    elif mode == "small":
        for x in (q, k, v):
            x.mul_(1e-3)
    elif mode == "mixed_scale":
        q.mul_(1e2)
        k.mul_(1e-2)
        v.mul_(10)
    elif mode == "amplified":
        q.mul_(3)
        k.mul_(3)
    elif mode == "high_scores":
        # Each scaled dot product is in [1000, 1007], far from FP32 overflow.
        q.zero_()[..., 0] = 8
        k.zero_()[..., 0] = 1000 + torch.arange(n, device=q.device) % 8
    elif mode in ("growing_max", "fixed_max"):
        # Q=8*e0 cancels 1/sqrt(64). The final causal query sees 32+32+3 keys.
        # V=e_tile exposes each tile's remaining probability mass separately.
        q.zero_()[..., 0] = 8
        k.zero_()
        v.zero_()
        scores = (0, 4, 8) if mode == "growing_max" else (4, 4, 4)
        for tile, score in enumerate(scores):
            rows = slice(32 * tile, 32 * (tile + 1))
            k[..., rows, 0] = score
            v[..., rows, tile] = 1
    elif mode == "constant_v":
        v = v[..., :1, :].expand_as(v).contiguous()
    elif mode in ("zero_q", "zero_k", "zero_v"):
        {"zero_q": q, "zero_k": k, "zero_v": v}[mode].zero_()
    elif mode not in ("random", "offset"):
        raise ValueError(mode)
    return q, k, v


def reference_attention(q, k, v, causal, dtype):
    # On this wheel CUDA FP64 softmax produced non-unit row sums at N=513.
    # Keep the high-precision reference independent of the CUDA backend.
    device = "cpu" if dtype == torch.float64 else q.device
    q, k, v = (x.to(device=device, dtype=dtype) for x in (q, k, v))
    n, d = q.shape[-2:]
    positions = torch.arange(n, device=q.device)
    result = torch.empty_like(q)
    # Chunk only GPU queries. Every softmax spans the full key dimension.
    chunk = QUERY_CHUNK if q.is_cuda else n
    for start in range(0, n, chunk):
        rows = slice(start, start + chunk)
        scores = (q[..., rows, :] @ k.transpose(-2, -1)) / math.sqrt(d)
        if not torch.isfinite(scores).all().item():
            raise ValueError("Non-finite reference score before masking")
        if causal:
            scores.masked_fill_(positions[None, :] > positions[rows, None], -math.inf)
        probabilities = torch.softmax(scores, dim=-1)
        row_error = (probabilities.sum(dim=-1) - 1).abs().max().item()
        if not math.isfinite(row_error) or row_error > 16 * torch.finfo(dtype).eps:
            raise ValueError(f"Invalid {dtype} softmax at query block {start}, row error {row_error}")
        result[..., rows, :] = probabilities @ v
    return result


def invariant(v, mode, causal):
    if v.size(-2) == 1 or mode in ("constant_v", "constant", "zeros", "zero_v"):
        return v
    if mode in ("zero_q", "zero_k"):
        if causal:
            count = torch.arange(1, v.size(-2) + 1, device=v.device)[:, None]
            return v.double().cumsum(dim=-2) / count
        return v.double().mean(dim=-2, keepdim=True).expand_as(v)


def metrics(actual, reference):
    if actual.shape != reference.shape:
        raise ValueError(f"Shape mismatch {actual.shape} vs {reference.shape}")
    a, r = actual.to(device=reference.device, dtype=torch.float64), reference.double()
    finite = torch.isfinite(a) & torch.isfinite(r)
    diff = (a - r).abs()
    limit = ATOL + RTOL * r.abs()
    violations = (~finite) | (diff > limit)
    valid_count = finite.sum().item()
    num_bad = violations.sum().item()

    def point(index):
        coord = [int(i) for i in torch.unravel_index(index.cpu(), a.shape)]

        def value(x):
            y = x[tuple(coord)].item()
            return y if math.isfinite(y) else str(y)

        return dict(bhnd=coord, actual=value(a), reference=value(r))

    # Invalid pairs always fail. Diagnostics summarize only finite pairs.
    error = torch.where(finite, diff, 0.0)
    relative = error / torch.where(finite, r.abs().clamp_min(REL_FLOOR), 1.0)
    result = dict(
        status="FAIL" if num_bad else "PASS", elements=a.numel(),
        actual_nan=a.isnan().sum().item(), actual_inf=a.isinf().sum().item(),
        reference_nan=r.isnan().sum().item(), reference_inf=r.isinf().sum().item(),
        violations=num_bad, finite_pairs=valid_count,
        max_abs=error.max().item() if valid_count else None,
        mean_abs=error.sum().item() / valid_count if valid_count else None,
        rmse=math.sqrt(error.square().sum().item() / valid_count) if valid_count else None,
        max_rel=relative.max().item() if valid_count else None,
        worst_abs=point(diff.masked_fill(~finite, -1).argmax()) if valid_count else None,
        worst_rel=point(relative.masked_fill(~finite, -1).argmax()) if valid_count else None,
    )
    if num_bad:
        result["worst_violation"] = point((diff - limit).masked_fill(~finite, math.inf).argmax())
    return result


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


def summarize_reference(results, name):
    checks = [(c["id"], c["checks"][name]) for c in results if name in c["checks"]]
    count = sum(m["finite_pairs"] for _, m in checks)
    summary = dict(checks=len(checks), finite_pairs=count,
                   violations=sum(m["violations"] for _, m in checks))
    if count:
        # Pool by element count so a singleton and a long sequence have appropriate weights.
        valid = [(i, m) for i, m in checks if m["finite_pairs"]]
        summary["mean_abs"] = sum(m["mean_abs"] * m["finite_pairs"] for _, m in valid) / count
        summary["rmse"] = math.sqrt(sum(m["rmse"] ** 2 * m["finite_pairs"] for _, m in valid) / count)
        for key in ("max_abs", "max_rel"):
            index, worst = max(valid, key=lambda item: item[1][key])
            summary[key] = worst[key]
            summary[key + "_case"] = index
    return summary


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
