"""Preserve host nearest-rank P95 and pilot inclusive quantiles separately."""
import math
import statistics as stats


def describe(values):
    median = stats.median(values)
    return dict(median=median, mean=stats.fmean(values), min=min(values), max=max(values),
                p95=sorted(values)[math.ceil(0.95 * len(values)) - 1],
                stddev=stats.pstdev(values), mad=stats.median(abs(x - median) for x in values))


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
