"""Chronological folds, frozen-model replay and matched accounting."""

import json
from pathlib import Path
from decimal import Decimal
from math import comb

import numpy as np
import prize_rules as pr
from tools import profit_accounting as pa
from tools.fetch_official_dlt import to_rows
from tools.v4_reconcile import read_activity, validate_pool
from tools.v9_factors import ranks

from . import storage as st, model as m


def payouts(con, end):
    """Extend only a verified V3 snapshot. Unknown prize terms stay unavailable."""
    paths = [
        st.BASE / ("official_dlt_" + part + ".csv")
        for part in ("draws", "prize_levels")
    ]
    manifest = json.loads(Path("configs/research_inputs.json").read_text())
    if any(st.digest(p.read_bytes()) != manifest[p.as_posix()] for p in paths):
        raise ValueError("计奖快照不一致")
    snap = pr.OfficialSnapshot(*paths)
    act = read_activity(Path("configs/v4_bonus_levels.csv"), snap)
    for i, detail in con.execute(
        "SELECT issue,detail FROM draws WHERE issue>? AND issue<=? ORDER BY issue",
        (snap.issues[-1], end),
    ):
        try:
            drawn, levels = to_rows([json.loads(detail)])
            snap.issues.append(i)
            snap.pool_after[i] = drawn[0]["pool_after"]
            snap.dates[i] = drawn[0]["draw_date"]
            if i >= 27000 or any("派奖" in a["level"] for a in levels):
                continue
            for a in levels:
                key = (i, a["level"])
                if key in snap.exact_amounts:
                    raise ValueError("重复奖级")
                amount = a["stake_amount"]
                snap.exact_amounts[key] = (
                    Decimal(str(amount))
                    if amount and amount > 0 and (a["stake_count"] or 0) > 0
                    else None
                )
            validate_pool(snap, i)
            snap._issue_set.add(i)
            act[i] = frozenset()
        except (ValueError, TypeError, KeyError, IndexError):
            continue

    from functools import lru_cache

    @lru_cache(maxsize=None)
    def money(issue, hits):
        if issue not in act:
            return None
        policy, certainty, _ = pa.resolve_tax_policy(issue, snap)
        if certainty == "unknown":
            return None
        try:
            return float(
                pa.settle_period_exact(
                    issue,
                    [hits],
                    snapshot=snap,
                    active_bonus_levels=act[issue],
                    tax_policy=policy,
                )["net"]
            )
        except ValueError:
            return None

    return money


def outcome(row, p, y):
    top = m.top5_from_probabilities(p, row["issue"])
    return dict(
        issue=row["issue"],
        day=row["day"],
        hits=int(y[np.array(top) - 1].sum()),
        p=p.tolist(),
        top=top,
        brier=float(np.mean((p - y) ** 2)),
        ic=float(ranks(p[None, None, :], y[None, :])[0, 0]),
        y=y.tolist(),
    )


def cash_record(rec, money):
    i, k = rec["issue"], rec["hits"]
    amounts = [money(i, j) for j in range(6)]
    weights = [comb(5, j) * comb(30, 5 - j) / comb(35, 5) for j in range(6)]
    rec["gross_after_tax"] = amounts[k]
    for key, count in (("random", 6), ("small_random", 4)):
        rec[key] = (
            None
            if None in amounts[:count]
            else sum(weights[j] * amounts[j] for j in range(count))
        )


def ledger(records, small):
    reward = [0 if small and r["hits"] > 3 else r["gross_after_tax"] for r in records]
    available = len(reward) - reward.count(None)
    result = dict(verified=available, cost=132 * len(records))
    if available < len(records):
        return result
    profit = np.array(reward, float) - 132
    curve = np.r_[0.0, np.cumsum(profit)]
    streak = longest = 0
    for v in profit:
        streak = streak + 1 if v < 0 else 0
        longest = max(streak, longest)
    baseline = [r["small_random" if small else "random"] for r in records]
    result.update(
        reward=float(sum(reward)),
        net=float(profit.sum()),
        roi=float(profit.sum() / result["cost"]),
        drawdown=float((np.maximum.accumulate(curve) - curve).max()),
        streak=longest,
        edge=None if None in baseline else float(np.mean(np.array(reward) - baseline)),
    )
    return result


def interval(diff):
    n = len(diff)
    if n < 100:
        return None
    sums = np.convolve(np.r_[diff, diff[:19]], np.ones(20), mode="valid")
    rng = np.random.default_rng(m.SEED)
    starts = rng.integers(n, size=(4999, (n + 19) // 20))
    totals = sums[starts[:, : n // 20]].sum(1)
    if n % 20:
        totals += np.convolve(
            np.r_[diff, diff[: n % 20 - 1]], np.ones(n % 20), mode="valid"
        )[starts[:, -1]]
    return np.quantile(totals / n, [0.025, 0.975]).tolist()


def summarize(records):
    if not records:
        return None
    b = np.array([r["brier"] for r in records])
    p = np.array([r["p"] for r in records]).ravel()
    y = np.array([r["y"] for r in records]).ravel()
    group = np.minimum(19, (p * 20).astype(int))
    return dict(
        n=len(records),
        start=records[0]["issue"],
        end=records[-1]["issue"],
        brier=float(b.mean()),
        gain=float(6 / 49 - b.mean()),
        ci=interval(6 / 49 - b),
        ic=float(np.mean([r["ic"] for r in records])),
        calibration=[
            [
                int((group == g).sum()),
                float(p[group == g].mean()),
                float(y[group == g].mean()),
            ]
            for g in np.unique(group)
        ],
        hits=np.bincount([r["hits"] for r in records], minlength=6).tolist(),
        full=ledger(records, False),
        small=ledger(records, True),
    )


def fold_validation(data, vectors, y, params, money, progress, size=200):
    start = len(y) - size * 4
    if start < 500:
        raise ValueError("早期训练期不足 500 期")
    records = {k: [] for k in ("model", "plain", "freq", "uniform")}
    gains = []
    for lo in range(start, len(y), size):
        progress(f"时间顺序验证，第 {len(gains)+1} / 4 段")
        fitted = m.fit(vectors[:lo], y[:lo], params)
        plain = m.fit(vectors[:lo], y[:lo], dict(params, interactions=[]))
        for t in range(lo, lo + size):
            a = vectors[t]
            row = data[t]
            ps = dict(
                model=m.infer(fitted, a)[0],
                plain=m.infer(plain, a)[0],
                freq=(a[:, 2] + 1 / 7) / 2,
                uniform=np.full(35, 1 / 7),
            )
            for name, p in ps.items():
                rec = outcome(row, p, y[t])
                cash_record(rec, money)
                records[name].append(rec)
        gains.append(
            float(6 / 49 - np.mean([r["brier"] for r in records["model"][-size:]]))
        )
    metrics = {k: summarize(v) for k, v in records.items()}
    ci = metrics["model"]["ci"]
    metrics["folds"] = gains
    metrics["passed"] = bool(ci and ci[0] > 0 and sum(g > 0 for g in gains) >= 3)
    return metrics, records


def train(data, params, money, progress):
    eligible = {r["issue"] for r in data if "balls" in r}
    x = m.encode(data, eligible)
    idx = [t for t in range(m.WARM, len(data)) if data[t]["issue"] in eligible]
    matrix = []
    for n, t in enumerate(idx):
        if n % 100 == 0:
            progress(f"构造历史因子 {n} / {len(idx)}")
        matrix.append(m.features(x[:t], data[t]["issue"]))
    a = np.array(matrix)
    n = sum(data[t]["day"] <= st.CUTOFF for t in idx)
    metrics, evidence = fold_validation(
        [data[t] for t in idx[:n]], a[:n], x[idx[:n]], params, money, progress
    )
    progress("拟合并冻结模型")
    model = m.fit(a, x[idx], params)
    model["missing_rows"] = int(np.any(np.isnan(a), axis=(1, 2)).sum())
    model["targets"] = [data[t]["issue"] for t in idx[-params["window"] :]]
    return model, metrics, evidence
