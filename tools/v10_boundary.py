"""Historical V10 accounts. Only synthetic fixtures are permitted locally."""

from pathlib import Path
import math
import numpy as np
from tools.v8_small import describe, cut
from tools.v9_screen import price
from tools.run_v5_audit import require_server
from tools.run_v6_profit import table
from tools.v5_baseline import read_csv
from tools.v7_states import load_states, protocol


def limit(net):
    balance = used = 0
    for value in net:
        if balance < -368:
            break
        balance += value
        used += 1
    return used, balance


def stress(hits, pay):
    awards = cut(pay)
    counts = np.bincount(hits, minlength=6)
    if len(counts) != 6 or awards[0] != awards[1]:
        raise ValueError("Invalid band")
    n = len(hits)
    total = int(counts @ awards)
    short = 13200 * n - total

    def need(k):
        step = awards[k] - awards[0]
        if short <= 0:
            return 0
        if step <= 0:
            return None
        m = math.ceil(short / step)
        return m if m <= counts[0] + counts[1] else None

    return dict(
        received=total / 100,
        gap=short / 100,
        roi=-short / (13200 * n),
        to2=need(2),
        to3=need(3),
        coef2=(awards[2] - awards[0]) / 100,
        coef3=(awards[3] - awards[0]) / 100,
        rhs=132 - awards[0] * int(sum(counts[:4])) / (100 * n),
    )


def interval(x):
    rng = np.random.default_rng(np.random.SeedSequence([20261221, 10, 1, 0, 0]))
    idx = rng.integers(800, size=(4999, 40))
    blocks = sum(np.roll(x, -i) for i in range(20))
    return np.quantile(blocks[idx].sum(axis=1) / 800, [0.025, 0.975]).tolist()


def accounts(out, ids, records):
    require_server()
    ledger = read_csv("outputs/v8/v8-01/ledger.csv")
    panels = {}
    for m in "UFLRN":
        group = [r for r in ledger if r["model"] == m]
        if [int(r["issue"]) for r in group] != ids.tolist():
            raise ValueError("Dates")
        panels[m] = np.array([int(r["k"]) for r in group])
    for j in range(5):
        row = records[f"M{j}", "ensemble"]
        if not j and not np.array_equal(panels["N"], row):
            raise ValueError("M0")
        if j:
            panels[f"M{j}"] = row
    small, full, alt, base = price(out, ids, [set(v) for v in zip(*panels.values())])
    bands = load_states(protocol())["representatives"]
    sums = []
    scenarios = []
    stops = []
    daily = []
    for m, k in panels.items():
        idx = (np.arange(800), k)
        x = small[idx] - 132
        fx = full[idx] - 132
        if not np.isfinite(fx).all():
            raise ValueError("Missing awards")
        if m in "UFLRN" and x.tolist() != [float(r["net"]) for r in ledger if r["model"] == m]:
            raise ValueError("V8 mismatch")
        sums.append(
            dict(
                model=m,
                **describe(x.tolist(), 132),
                ci=interval(x),
                c1=base.mean(),
                gain=(x - base).mean(),
                gain_ci=interval(x - base),
                full_net=fx.sum(),
                full_roi=fx.mean() / 132,
                full_ci=interval(fx),
                early_no_tax=(alt[idx] - 132).sum(),
                **{f"k{j}": int(sum(k == j)) for j in range(6)},
            )
        )
        for band, pay in bands.items():
            scenarios.append(dict(model=m, band=band, **stress(k, pay)))
        for basis, net in [("small", x), ("full", fx)]:
            for n in (10, 30, 100, 800):
                used, bal = limit(net[:n])
                stops.append(
                    dict(
                        model=m,
                        basis=basis,
                        n=n,
                        used=used,
                        balance=bal,
                        first_skip=ids[used] if used < n else None,
                    )
                )
        daily.extend(
            dict(model=m, issue=i, k=h, small=a, full=b, c1=c)
            for i, h, a, b, c in zip(ids, k, x, fx, base)
        )
    for key, rows in [
        ("accounts", sums),
        ("stress", scenarios),
        ("limits", stops),
        ("daily", daily),
    ]:
        table(out, key, rows)
