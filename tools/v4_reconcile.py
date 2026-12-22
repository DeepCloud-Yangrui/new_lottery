"""Reconcile only the archived F1 predictions, never train or select tickets."""

import csv
import json
from decimal import Decimal

import numpy as np

import prize_rules as pr
from tools import profit_accounting as pa
from tools.f1_earnings_diagnostic import load_predictions
from tools.run_v4_audit import write


def validate_pool(snapshot, issue):
    pool = snapshot.pool_before(issue)
    if pool is None:
        raise ValueError(f"missing preceding pool {issue}")
    amounts = pr.ERA3_HIGH_AMOUNT if pool >= pr.ERA3_POOL_THRESHOLD else pr.BASIC_AMOUNT["era3"]
    for level, amount in amounts.items():
        if amount is not None and snapshot.exact_amounts.get((issue, level)) != amount:
            raise ValueError(f"fixed award tier mismatch {issue} {level}")


def read_activity(path, snapshot):
    for i in snapshot.issues:
        if 26014 <= i <= 26067:
            validate_pool(snapshot, i)
    active = {issue: set() for issue in snapshot.issues}
    expected = {
        (i, level)
        for i, name in snapshot.levels
        if i >= 20129
        for level, bonus in pr.BONUS_LEVELS.items()
        if name == bonus
    }
    with path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            i, level = int(row["issue"]), row["level"]
            if (i, level) not in expected or row["active"] != "1":
                raise ValueError(f"unverified/duplicate activity {i} {level}")
            expected.remove((i, level))
            eligible = 25038 <= i <= 25057 or 26050 <= i <= 26066
            if row["eligible"] != str(int(eligible)) or not row["source"]:
                raise ValueError(f"eligibility {i}")
            if eligible:
                if i <= 25057 and i > 25055 and level not in {"一等奖", "二等奖"}:
                    raise ValueError("expired fixed award")
                if not snapshot.exact_amounts.get((i, pr.BONUS_LEVELS[level])):
                    raise ValueError(f"unverified payment {i} {level}")
                active[i].add(level)
    if expected:
        raise ValueError("missing campaign rows")
    return active


def check_f1(records, issues):
    if set(records) != set("UFLRN") or len(issues) != 800 or len(set(issues)) != 800:
        raise ValueError("incomplete F1 input")
    for model, group in records.items():
        if [r["issue"] for r in group] != list(issues):
            raise ValueError(f"misaligned F1 {model}")
        for j, r in enumerate(group):
            if r["train_end"] >= r["issue"] or r["fold"] != j // 200:
                raise ValueError("temporal leakage")
            if (
                len(set(r["top5"])) != 5
                or len(r["top5"]) != 5
                or not set(r["top5"]) <= set(range(1, 36))
            ):
                raise ValueError("invalid F1 Top-5")


def reconcile(records, snapshot, activity):
    actual = {
        int(r.issue): {int(getattr(r, f"front_{j}")) for j in range(1, 6)}
        for r in snapshot.draws.itertuples()
    }
    if len(actual) != len(snapshot.draws):
        raise ValueError("duplicate draw")
    result = {}
    for model, group in records.items():
        rows = result[model] = []
        for r in group:
            i, picks = r["issue"], r["top5"]
            if (
                i <= r["train_end"]
                or len(picks) != 5
                or len(set(picks)) != 5
                or not all(1 <= p <= 35 for p in picks)
                or len(actual[i]) != 5
                or list(r["y"]) != [int(j in actual[i]) for j in range(1, 36)]
            ):
                raise ValueError(f"bad prediction or outcome {i}")
            k = len(actual[i].intersection(picks))
            policy, certainty, _ = pa.resolve_tax_policy(i, snapshot)
            if certainty == "unknown":
                raise ValueError(f"missing draw date {i}")
            cash = pa.settle_period_exact(
                i, [k], snapshot=snapshot, active_bonus_levels=activity[i], tax_policy=policy
            )
            old = pa.settle_period(i, [k], snapshot=snapshot, bonus_eligible=True)
            eligible = pa.settle_period(i, [k], snapshot=snapshot, bonus_eligible=bool(activity[i]))
            if old["labels"]["is_estimate"] or eligible["labels"]["is_estimate"]:
                raise ValueError(f"fallback {i}")
            by = cash.pop("gross_by_level")
            fixed = cash["gross"] - sum(by.get(l, 0) for l in ("一等奖", "二等奖"))
            rows.append(
                dict(
                    **cash,
                    model=model,
                    hits=k,
                    levels=json.dumps(by, default=str, ensure_ascii=False),
                    bonus_levels=",".join(sorted(activity[i])),
                    old=old["profit"],
                    eligible=eligible["profit"],
                    eligibility_delta=eligible["profit"] - old["profit"],
                    precision_delta=cash["profit"] - eligible["profit"],
                    profit_alt=cash["profit"] + (cash["tax"] if i == 23113 else 0),
                    no_jackpot=fixed - pa.exact_tax(fixed, policy) - cash["cost"],
                )
            )
    return result


def describe(rows, blocks, resamples):
    profits = [r["profit"] for r in rows]
    total = sum(profits)
    cost = sum(r["cost"] for r in rows)
    equity = peak = drawdown = Decimal(0)
    streak = longest = 0
    for p in profits:
        equity += p
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
        streak = streak + 1 if p < 0 else 0
        longest = max(longest, streak)
    intervals = {}
    n = len(rows)
    for length in blocks:
        rng = np.random.default_rng(20261217)
        starts = rng.integers(0, n, size=(resamples, (n + length - 1) // length))
        ix = (starts[:, :, None] + np.arange(length)).reshape(resamples, -1)[:, :n] % n
        means = np.array(profits, dtype=float)[ix].mean(axis=1)
        intervals[length] = np.quantile(means, [0.025, 0.975]).tolist()
    return dict(
        n=n,
        cost=cost,
        profit=total,
        mean=total / n,
        roi=total / cost,
        **{k: sum(r[k] for r in rows) for k in ("gross", "tax", "old", "eligible", "profit_alt")},
        roi_no_jackpot=sum(r["no_jackpot"] for r in rows) / cost,
        max_drawdown=drawdown,
        max_loss_calendar=longest,
        max_loss_bet=longest,
        hits=[sum(r["hits"] == k for r in rows) for k in range(6)],
        descriptive_intervals=intervals,
    )


def execute(config, inputs, out, manifest, guard):
    snap = pr.OfficialSnapshot(inputs["draws"], inputs["levels"])
    records = load_predictions(str(inputs["predictions"].parent))
    check_f1(records, [i for i in snap.issues if 20129 <= i <= 26042])
    activity = read_activity(inputs["activity"], snap)
    if manifest["smoke"]:
        records = {
            m: [r for r in group if r["issue"] in {20129, 23113, 25038, 25055, 25056, 26042}]
            for m, group in records.items()
        }
    accounts = reconcile(records, snap, activity)
    summary = {}
    for key, rows in accounts.items():
        guard()
        summary[key] = describe(rows, **config["A"])
    for name in ("ledger", "diff"):
        with (out / f"{name}.csv").open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(accounts["U"][0]))
            writer.writeheader()
            for rows in accounts.values():
                writer.writerows(
                    r
                    for r in rows
                    if name == "ledger" or r["eligibility_delta"] or r["precision_delta"]
                )
    write(out / "summary.json", summary)
    manifest["counts"] = {m: len(rows) for m, rows in accounts.items()}
    unresolved = []
    if not manifest["smoke"]:
        for field, expected in {
            "gross": [22044, 34494, 21465, 21171, 30369],
            "cost": [105600] * 5,
            "old": [-82770, -72420, -82767, -82622, -73020],
            "eligible": [-83538, -73761, -84099, -84384, -75192],
            "profit": [-83556, -73806, -84135, -84429, -75231],
            "profit_alt": [-83556, -71106, -84135, -84429, -75231],
        }.items():
            for m, target in zip("UFLRN", expected):
                if summary[m][field] != target:
                    unresolved.append([m, field, target, summary[m][field]])
    write(out / "unresolved.json", unresolved)
    if unresolved:
        raise ValueError("unexplained reconciliation differences")
