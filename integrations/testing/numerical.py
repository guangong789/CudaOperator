"""FP32 tolerances and operator diagnostics. Inference adds its own device assertions."""
import math

import torch

SEED = 2026
ATOL, RTOL = 1e-5, 1e-4
REL_FLOOR = 1e-12


def cpu64(x):
    return x.to(device="cpu", dtype=torch.float64)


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
