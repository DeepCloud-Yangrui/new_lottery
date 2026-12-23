"""Exact planned binomial tails for two fixed directions, no optional stopping."""
import numpy as np
from scipy.stats import binom

from tools.v5_baseline import protocol


def _curve(ns, p0, delta):
    if not 0 < p0 < 1 or not 0 <= p0+delta <= 1 or not delta or np.any(ns < 1):
        raise ValueError("Invalid effect or sample size")
    # Invert the discrete distribution and verify both sides of every cutoff.
    if delta > 0:
        k = binom.isf(.025, ns, p0).astype(int)+1
        k += (binom.sf(k-1, ns, p0) > .025)
        k -= (binom.sf(k-2, ns, p0) <= .025)
        boundary = binom.sf(k-1, ns, p0)
        neighbor = binom.sf(k-2, ns, p0)
        power = binom.sf(k-1, ns, p0+delta)
    else:
        k = binom.ppf(.025, ns, p0).astype(int)-1
        k += (binom.cdf(k+1, ns, p0) <= .025)
        k -= (binom.cdf(k, ns, p0) > .025)
        boundary = binom.cdf(k, ns, p0)
        neighbor = binom.cdf(k+1, ns, p0)
        power = binom.cdf(k, ns, p0+delta)
    if not np.all((boundary <= .025) & (neighbor > .025) & np.isfinite(power)):
        raise ArithmeticError("Invalid binomial threshold")
    return k, power


def exact_power(n: int, p0: float, delta: float) -> dict:
    k, power = _curve(np.array([n]), p0, delta)
    return dict(k=int(k[0]) if 0 <= k[0] <= n else None, power=float(power[0]))


def common(*curves):
    ok = np.flatnonzero(np.min(curves, axis=0) >= .8)
    return int(ok[0]+1) if len(ok) else None


def design(targets: dict, *, frozen: dict) -> dict:
    if targets != frozen or set(targets) != {"S", "P"}:
        raise ValueError("Target changed")
    cfg = protocol()
    ns = np.arange(1, cfg["max_n"]+1)
    scenarios = []
    rows = []
    for fraction in cfg["fractions"]:
        curves = {}
        cuts = {}
        for tag, p0 in [("S", 1/7), ("P", 2/119)]:
            t = targets[tag]
            d = t["count"]/t["n"]-p0
            if d != t["delta"] or d*t["sign"] <= 0:
                raise ValueError("Direction changed")
            cuts[tag], curves[tag] = _curve(ns, p0, fraction*d)
        joint_n = common(*curves.values())
        first = {tag: common(values) for tag, values in curves.items()}
        scenarios.append(dict(fraction=fraction, first=first, common_n=joint_n))
        points = {100, 300, cfg["wait_cap"], joint_n, *first.values()} - {None}
        for n in sorted(points):
            for tag in curves:
                k = int(cuts[tag][n-1])
                rows.append(dict(fraction=fraction, target=tag, n=n, k=k if 0 <= k <= n else None,
                                 power=float(curves[tag][n-1])))
    n = next(r["common_n"] for r in scenarios if r["fraction"] == cfg["primary"])
    return dict(scenarios=scenarios, rows=rows, primary_n=n,
                within_cap=n is not None and n <= cfg["wait_cap"])
