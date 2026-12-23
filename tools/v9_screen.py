"""Primary V9 factor diagnostics and two complementary return ledgers."""

from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, binomtest
from tools.v9_factors import CFG, binary, ranks, ties
from tools.v9_ablation import ci
from tools.v4_null import history
from tools.run_v8_small import (
    pr,
    pa,
    paths,
    read_activity,
    read_csv,
    load_predictions,
    PRED,
    WEIGHTS,
    DEN,
    load_states,
    protocol,
    edge,
)
from tools.run_v6_profit import save, table
from tools.v8_small import holm, describe


def inference(ic, null):
    if ic.shape != (800, 32) or null.shape != (9999, 2, 32):
        raise ValueError("Panel shape")
    avg = ic.mean(0)
    b = (abs(null[:, 0]) >= abs(avg)).sum(0)
    p = (b + 1) / 10000
    intervals = np.array([binomtest(int(x), 9999).proportion_ci(0.95) for x in b])
    intervals[7] = 1
    p[7] = 1
    adj = holm(p)
    upper = holm(intervals[:, 1])
    folds = ic.reshape(4, 200, 32).mean(1)
    stable = ((folds * avg > 0).sum(0) >= 3) & (((4 * avg - folds) * avg > 0).all(0))
    result = []
    for j in range(32):
        row = dict(
            id=f"F{j+1:03}",
            mean=float(avg[j]),
            ci=ci(ic[:, j], 20),
            folds=folds[:, j].tolist(),
            tails=int(b[j]),
            mc_se=float(np.sqrt(p[j] * (1 - p[j]) / 10000)),
            p=p[j],
            holm=adj[j],
            mc_bounds=intervals[j].tolist(),
            upper_holm=upper[j],
            stable=bool(stable[j]),
            passed=bool(stable[j] and adj[j] <= 0.05 and upper[j] <= 0.05),
        )
        for idx, n in enumerate([800, 450]):
            sim = null[:, idx, j]
            crit = np.quantile(abs(sim), 1 - 0.05 / 32, method="higher")
            row[f"shift{n}"] = float(crit - np.quantile(sim, 0.2))
        result.append(row)
    return result


def clusters(c):
    left = set(range(len(c)))
    groups = {}
    while left:
        head = min(left)
        todo = [head]
        while todo:
            k = todo.pop()
            if k not in left:
                continue
            groups[k] = head + 1
            left.remove(k)
            todo.extend(i for i in left if abs(c[k, i]) >= 0.90)
    return groups


def quotes(quote, required):
    return [quote(k) if k < 4 or k in required else None for k in range(6)]


def price(out, ids, required):
    files = {k: v[0] for k, v in paths().items()}
    snap = pr.OfficialSnapshot(files["draws"], files["levels"])
    acts = read_activity(Path(files["activity"]), snap)
    elig = {int(r["issue"]): r["eligible"] for r in read_csv(files["activity"])}
    ledger = [r for r in read_csv("outputs/v8/v8-01/ledger.csv") if r["model"] == "U"]
    small = np.array([[int(r[f"pay{k}"]) for k in range(6)] for r in ledger]) / 100
    base = small @ np.array(WEIGHTS) / DEN - 132
    full = []
    alt = []
    env = []
    for t, i in enumerate(ids.tolist()):
        if int(ledger[t]["issue"]) != i:
            raise ValueError("calendar mismatch")
        policy, certainty, _ = pa.resolve_tax_policy(i, snap)

        def quote(k):
            return pa.settle_period_exact(
                i, [k], snapshot=snap, active_bonus_levels=acts[i], tax_policy=policy
            )

        grid = quotes(quote, required[t])
        full.append([float(v["net"]) if v else np.nan for v in grid])
        alt.append(
            [
                (
                    float(
                        v["gross"] if certainty == "uncertain" and v["gross"] > 10000 else v["net"]
                    )
                    if v
                    else np.nan
                )
                for v in grid
            ]
        )
        if not np.array_equal(full[-1][:4], small[t, :4]):
            raise ValueError("settlement")
        pool = snap.pool_before(i)
        tier = "legacy" if i < 26014 else ("high" if pool >= pr.ERA3_POOL_THRESHOLD else "base")
        pay = small[t]
        env.append(
            dict(
                issue=i,
                F041=pool,
                F042=tier,
                F043="unknown_pre_sale",
                F044=elig.get(i, "no_campaign_record"),
                effective_after="|".join(sorted(acts[i])),
                F045=base[t] + 132,
                F046_rhs=132 - pay[0] * sum(WEIGHTS[:4]) / DEN,
                F046_p1=pay[1] - pay[0],
                F046_p2=pay[2] - pay[0],
                F046_p3=pay[3] - pay[0],
            )
        )
    table(out, "environment", env)
    states = load_states(protocol())
    old = read_csv("outputs/v8/v8-01/lines.csv")
    for pay, r in zip(states["fixed"], old[:103], strict=True):
        if any(abs(float(r[k]) - v) > 1e-10 for k, v in edge(pay).items() if v is not None):
            raise ValueError("V8 threshold")
    return small, np.array(full), np.array(alt), base


def combos(out, front, y, small):
    allgroups = np.array(list(combinations(range(1, 36), 5)))

    def shape(x):
        return [
            x.sum(-1),
            np.ptp(x, axis=-1),
            (x % 2).sum(-1),
            (x > 17).sum(-1),
            (np.diff(x, axis=-1) == 1).sum(-1),
            np.diff(x, axis=-1).std(-1),
        ]

    counts = []
    for j, col in enumerate(shape(allgroups)):
        for val, count in zip(*np.unique(np.round(col, 10), return_counts=True)):
            counts.append(dict(id=f"F0{33+j}", value=val, n=count))
    table(out, "combination_reference", counts)
    prev = Counter(map(tuple, front[:2060]))
    x = binary(front)
    records = load_predictions(str(PRED.parent))
    rows = []
    p = 10 / 595
    for t in range(800):
        h = x[1860 + t : 2060 + t]
        w = (h.T @ h - 200 * p) / np.sqrt(200 * p * (1 - p))
        last = set(front[t + 2059])
        for m, g in records.items():
            r = g[t]
            b = np.array(sorted(r["top5"]))
            k = int(y[t, b - 1].sum())
            rows.append(
                dict(
                    model=m,
                    issue=r["issue"],
                    k=k,
                    net=small[t, k] - 132,
                    overlap=len(last & set(b - 1)),
                    **{f"F0{33+j}": v for j, v in enumerate(shape(b))},
                    F039=prev[tuple(b - 1)],
                    F040=np.mean([w[i, j] for i, j in combinations(b - 1, 2)]),
                )
            )
        prev[tuple(front[t + 2060])] += 1
    table(out, "combination", rows)


def report(out, n):
    ids, balls = history(CFG["history"])
    front = balls[:, :5] - 1
    ids = ids[-800:]
    y = binary(front[-800:])
    obs = np.load(n / "observed.npz")
    v, ic = obs["values"], obs["ic"]
    if not np.array_equal(ids, obs["ids"]):
        raise ValueError("dates")
    null = np.load(n / "null.npy")
    result = inference(ic, null)
    tie = ties(ids)
    required = [set() for _ in ids]
    for sign in [-1, 1]:
        sel = np.lexsort((np.broadcast_to(tie[:, None], v.shape), sign * v), axis=2)[:, :, :5]
        hits = np.take_along_axis(y[:, None], sel, axis=2).sum(2).astype(int)
        for needed, ks in zip(required, hits):
            needed.update(ks)
    small, full, alt, base = price(out, ids, required)
    combos(out, front, y, small)
    z = rankdata(v, axis=2) - 18
    z /= np.maximum(1e-15, np.linalg.norm(z, axis=2, keepdims=True))
    corr = (z @ z.transpose(0, 2, 1)).mean(0)
    np.savetxt(out / "correlation.csv", corr, delimiter=",")
    groups = clusters(corr)
    order = np.lexsort((np.broadcast_to(tie[:, None], v.shape), -v), axis=2)
    labels = np.take_along_axis(y[:, None], order, axis=2)
    layers = labels.reshape(800, 32, 5, 7).sum(3).mean(0)
    decay = np.array([ranks(v[:781], y[t - 1 : t + 780]).mean(0) for t in (1, 3, 5, 10, 20)])
    fees = []
    daily = []
    for j, r in enumerate(result):
        val = v[:, j]
        xc = val - val.mean(1, keepdims=True)
        const = np.ptp(val, axis=1) == 0
        xc[const] = 0
        raw = (xc * y).sum(1) / np.maximum(1e-15, np.linalg.norm(xc, axis=1) * np.sqrt(30 / 7))
        std = ic[:, j].std()
        r.update(
            cluster=groups[j],
            constant=int(sum(const)),
            raw=raw.mean(),
            icir=r["mean"] / std if std else None,
            layers=layers[j].tolist(),
            spread=layers[j, 0] - layers[j, -1],
            decay=decay[:, j].tolist(),
            direction="high" if r["mean"] >= 0 else "low",
            qualified=False,
        )
        for direction in ["high", "low"]:
            idx = order[:, j, :5] if direction == "high" else np.lexsort((tie, val), axis=1)[:, :5]
            k = np.take_along_axis(y, idx, axis=1).sum(1).astype(int)
            pos = (np.arange(800), k)
            x = small[pos] - 132
            fx = full[pos] - 132
            if not np.isfinite(fx).all():
                raise ValueError("Missing observed payout")
            gap = ci(x - base, 20)
            if direction == r["direction"]:
                r.update(
                    qualified=bool(r["passed"] and gap[0] > 0),
                    small_net=x.mean(),
                    gain=(x - base).mean(),
                    gain_ci=gap,
                )
            fees.append(
                dict(
                    id=r["id"],
                    direction=direction,
                    **describe(x.tolist(), 132),
                    **{f"k{i}": sum(k == i) for i in range(6)},
                    recovery=x.mean() + 132,
                    gain=(x - base).mean(),
                    gain_ci=gap,
                    net_ci=ci(x, 20),
                    full_mean=fx.mean(),
                    full_roi=fx.mean() / 132,
                    early_no_tax_bound=alt[pos].mean() - 132,
                )
            )
            for t, i in enumerate(ids):
                daily.append(
                    dict(
                        id=r["id"],
                        direction=direction,
                        issue=i,
                        k=k[t],
                        small=x[t],
                        full=fx[t],
                        base=base[t],
                        ic=ic[t, j],
                    )
                )
    table(out, "daily", daily)
    table(out, "economics", fees)
    table(out, "screen", result)
    qualifies = [r["id"] for r in result if r["qualified"]]
    save(
        out / "gate.json",
        dict(
            rank=[r["id"] for r in result if r["passed"]],
            economic=qualifies,
            groups=sorted(set(r["cluster"] for r in result if r["qualified"])),
            n=len(qualifies),
        ),
    )
