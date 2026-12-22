"""V8 small-prize counterfactual. Amounts enter in cents, outputs in yuan."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import comb, sqrt
from tools.v7_states import COST, DEN, WEIGHTS
from tools.v7_budget_dp import permitted


def cut(pay):
    if len(pay) != 6 or any(type(v) != int or v < 0 for v in pay) or max(pay[:4]) * 3 >= 1000000:
        raise ValueError("Invalid small awards or tax range")
    return tuple(pay[:4]) + (0, 0)


def edge(pay):
    a, b, c, d, _, _ = cut(pay)
    if a != b or not a < c < d:
        raise ValueError("Unexpected awards")
    mass = F(sum(WEIGHTS[:4]), DEN)
    rhs = COST - a * mass
    mean = F(sum(v * w for v, w in zip(cut(pay), WEIGHTS)), DEN) - COST
    out = dict(
        mean=float(mean / 100),
        roi=float(mean / COST),
        rhs=float(rhs / 100),
        coef2=(c - a) / 100,
        coef3=(d - a) / 100,
    )
    for j, v in [(2, c), (3, d)]:
        q = F(WEIGHTS[j], DEN) - mean / (v - a)
        out[f"p{j}_only"] = float(q) if 0 <= q <= mass - F(WEIGHTS[5 - j], DEN) else None
    return out


def control(pay, n, h):
    weights = [comb(h, k) * comb(n - h, 5 - k) for k in range(6)]
    size = comb(n, 5)
    x = [v / 100 - 132 for v in cut(pay)]
    mu = sum(a * b for a, b in zip(weights, x)) / size
    var = sum(a * (b - mu) ** 2 for a, b in zip(weights, x)) / size
    return (
        3 * mu,
        3 * (size - 3) / (size - 1) * var,
        1 - comb(size - sum(weights[2:4]), 3) / comb(size, 3),
    )


def structure(groups, pool):
    sets = list(map(frozenset, groups))
    if (
        len(pool) != 9
        or len(sets) != 3
        or len(set(sets)) != 3
        or any(len(s) != 5 or not s <= pool for s in sets)
    ):
        raise ValueError("Invalid three groups")
    return sum(len(a & b) for a, b in combinations(sets, 2)) / 3, len(set.union(set(), *sets))


def describe(x, cost):
    equity = peak = dd = longest = streak = 0
    for net in x:
        equity += net
        peak = max(equity, peak)
        dd = max(dd, peak - equity)
        streak = streak + 1 if net < 0 else 0
        longest = max(streak, longest)
    return dict(
        total=equity, mean=equity / len(x), roi=equity / (len(x) * cost), dd=dd, streak=longest
    )


def holm(p):
    out = [0] * len(p)
    prev = 0
    for rank, i in enumerate(sorted(range(len(p)), key=p.__getitem__)):
        prev = out[i] = min(1, max(prev, p[i] * (len(p) - rank)))
    return out


def budget(seq):
    """Two ledgers for paths ever positive vs never positive. Frozen mass remains in denominator."""
    live = {(0, False): 1}
    scale = 1
    safe = 0
    frozen = Counter()
    rows = []
    plays = net = prior = F(0)
    median = 0
    for t, p in enumerate(seq, 1):
        pay = cut(p)
        stop = F(frozen["loss"], scale)
        reach = 1 - stop
        plays += reach
        median += int(2 * reach > 1)
        net += reach * (F(sum(a * b for a, b in zip(pay, WEIGHTS)), DEN) - COST) / 100
        scale *= DEN
        safe *= DEN
        for key in frozen:
            frozen[key] *= DEN
        dst = defaultdict(int)
        change = Counter()
        for amount, w in zip(pay, WEIGHTS):
            change[amount - COST] += w
        bound = (len(seq) - t) * COST
        for (bal, ever), mass in live.items():
            for delta, w in change.items():
                after = bal + delta
                if after > bound:
                    safe += mass * w
                else:
                    dst[after, ever or after > 0] += mass * w
        live = {}
        counts = Counter()
        for (bal, ever), mass in dst.items():
            if bal < -50000:
                raise ArithmeticError("Over limit")
            if permitted(bal):
                live[bal, ever] = mass
                target = counts
            else:
                target = frozen
            target["profit" if bal > 0 else "loss" if bal < 0 else "tie"] += mass
            if ever:
                target["ever"] += mass
                if bal < 0:
                    target["ever_loss"] += mass
            for k in [300, 400, 500]:
                if bal <= -100 * k:
                    target["touch" if k == 500 else f"loss{k}"] += mass
        counts.update(frozen)
        counts["profit"] += safe
        counts["ever"] += safe
        if (
            sum(counts[k] for k in ("profit", "loss", "tie")) != scale
            or safe + sum(live.values()) + frozen["loss"] != scale
        ):
            raise ArithmeticError("Mass mismatch")
        row = {
            k: F(counts[k], scale)
            for k in "profit loss tie ever ever_loss loss300 loss400 touch over".split()
        }
        row.update(
            t=t,
            reach=reach,
            stopped=stop,
            first_stop=stop - prior,
            cannot_next=F(frozen["loss"], scale),
            mean_plays=plays,
            median_plays=median,
            expected_net=net,
            roi=net / (132 * plays),
        )
        rows.append(row)
        prior = stop
    return rows
