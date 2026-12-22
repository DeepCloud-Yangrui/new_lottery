"""Conditional co-occurrence under independent, uniform 5-of-35 draws."""
from fractions import Fraction
from math import comb


def pair_weights(n: int, a: int, b: int) -> dict[int, int]:
    if n < 1 or not 0 <= a <= n or not 0 <= b <= n:
        raise ValueError("Invalid margins")
    lo, hi = max(0, a+b-n), min(a,b)
    # Same-draw odds ratio: (2*87)/(15*15). Common factors cancel.
    return {x: comb(a,x)*comb(n-a,b-x)*58**x*75**(hi-x) for x in range(lo, hi+1)}


def pair_summary(n: int, a: int, b: int, t: int) -> dict:
    weights = pair_weights(n,a,b)
    if t not in weights:
        raise ValueError("Infeasible co-occurrence")
    total = sum(weights.values())
    below = sum(w for x,w in weights.items() if x < t)
    tail = min(total-below, below+weights[t])
    cumulative = 0
    lo = None
    for x, w in weights.items():
        cumulative += w
        if lo is None and 40*cumulative >= total:
            lo = x
        if 40*cumulative >= 39*total:
            hi = x
            break
    return dict(mean=Fraction(sum(x*w for x,w in weights.items()), total),
                lo=lo, hi=hi, p=min(1, 2*tail/total))


def pair_table(base):
    n = len(base["rows"])
    result = []
    for (i,j), t in base["pair"].items():
        a, b = base["single"][i,], base["single"][j,]
        row = pair_summary(n,a,b,t)
        mean = row.pop("mean")
        raw = Fraction(t,n) - Fraction(2,119)
        marginal = mean/n - Fraction(2,119)
        residual = (t-mean)/n
        if raw != marginal+residual:
            raise ArithmeticError("Conditional decomposition mismatch")
        result.append(dict(key=f"{i}-{j}", target=[i,j] == base["targets"]["P"]["ids"],
                           a=a, b=b, count=t, mean=float(mean), **row,
                           raw_pp=float(100*raw), marginal_pp=float(100*marginal),
                           residual_pp=float(100*residual)))
    return result
