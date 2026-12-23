"""Uniform front, all backs. Published floats are retrospective references only."""

from decimal import Decimal as D, localcontext
from math import comb
from pathlib import Path

import prize_rules as pr
from tools import profit_accounting as pa

N = comb(35, 5)
LEVELS = tuple(pr.LEVEL_CONDITIONS["era3"])
FLOATS = frozenset(("一等奖", "二等奖"))
BACK = ((2, 1), (1, 20), (0, 45))


def synthetic():
    """Standalone fixture without access to real snapshots."""
    snap = pr.OfficialSnapshot.__new__(pr.OfficialSnapshot)
    snap.ok = snap.explicit = True
    snap._issue_set = {26050}
    amounts = dict(pr.BASIC_AMOUNT["era3"], 一等奖=1234567, 二等奖=234567)
    levels = set(amounts) - FLOATS
    for name in levels:
        amounts[pr.BONUS_LEVELS[name]] = D(amounts[name]) / (
            1 if name == "七等奖" else 2
        )
    snap.exact_amounts = {(26050, l): D(v) for l, v in amounts.items()}
    snap.levels = {key: (amt, 1) for key, amt in snap.exact_amounts.items()}
    return snap, levels


def net(gross, policy):
    return gross - pa.exact_tax(gross, policy)


def settlement_grid(issue, snapshot, active_levels, tax_policy) -> list[dict]:
    if (
        pr.era_of(issue) != "era3"
        or active_levels is None
        or FLOATS.intersection(active_levels)
    ):
        raise ValueError("Expected explicit seven-tier fixed award eligibility")

    def get(levels):
        return pr.get_prize_table(
            issue,
            mode="official",
            snapshot=snapshot,
            exact=True,
            active_bonus_levels=frozenset(levels),
        )

    base, full = get([]), get(active_levels)
    rows = []
    for k in range(6):
        fixed = bonus = floating = D(0)
        missing = []
        notes = {}
        for back, count in BACK:
            level = pr.level_of(issue, k, back)
            if not level:
                continue
            notes[level] = notes.get(level, 0) + count
            hit = (k, back)
            if level in FLOATS:
                if hit not in full:
                    missing.append(level)
                else:
                    floating += full[hit] * count
            else:
                if hit not in full or hit not in base:
                    raise ValueError("Missing fixed award")
                fixed += base[hit] * count
                bonus += (full[hit] - base[hit]) * count
        fixed_net = net(fixed, tax_policy)
        subtotal = net(fixed + bonus, tax_policy)
        cash = None
        if not missing:
            cash = pa.settle_period_exact(
                issue,
                [k],
                snapshot=snapshot,
                active_bonus_levels=frozenset(active_levels),
                tax_policy=tax_policy,
            )
            if cash["gross"] != fixed + bonus + floating or cash["cost"] != 132:
                raise ArithmeticError("Inconsistent payout")
        rows.append(
            dict(
                issue=issue,
                k=k,
                weight=comb(5, k) * comb(30, 5 - k),
                fixed=fixed,
                bonus=bonus,
                floating=floating if cash else None,
                fixed_net=fixed_net,
                bonus_net=subtotal - fixed_net,
                fixed_total_net=subtotal,
                floating_net=cash["net"] - subtotal if cash else None,
                gross=cash["gross"] if cash else None,
                tax=cash["tax"] if cash else None,
                net=cash["net"] if cash else None,
                missing="|".join(missing),
                **{level: notes.get(level, 0) for level in LEVELS},
            )
        )
    return rows


def summary(rows):
    with localcontext() as ctx:
        ctx.prec = 50
        if [r["k"] for r in rows] != list(range(6)) or sum(
            r["weight"] for r in rows
        ) != N:
            raise ValueError("Coverage")

        def total(key):
            if any(r[key] is None for r in rows):
                return None
            return sum(r["weight"] * r[key] for r in rows)

        fixed = total("fixed_total_net")
        paid = total("net")
        profit = paid / N - 132 if paid is not None else None
        if paid is not None and (
            total("gross") - total("tax") != paid
            or total("fixed_net") + total("bonus_net") + total("floating_net") != paid
        ):
            raise ArithmeticError("Ledger mismatch")
        avg = {
            key: total(key) / N if total(key) is not None else None
            for key in (
                "fixed",
                "bonus",
                "floating",
                "tax",
                "fixed_net",
                "bonus_net",
                "floating_net",
                "net",
            )
        }
        return dict(
            **avg,
            cost=132,
            new_incentive=0,
            extra_cost=0,
            break_even=(132 * N - fixed) / D("0.8"),
            fixed_gap=132 - fixed / N,
            profit=profit,
            roi=profit / 132 if profit is not None else None,
            status="published_reference" if paid is not None else "unidentified",
            missing=rows[5]["missing"],
        )


def sensitivity(rows):
    out = {}
    for level in LEVELS:
        gain = D(0)
        for r in rows:
            if not r[level]:
                continue
            # At k=5 even the fixed component alone is above the tax threshold.
            gross = r["gross"] if r["gross"] is not None else r["fixed"] + r["bonus"]
            if r["gross"] is None and gross <= 10000:
                raise ValueError("Unknown tax band")
            gain += r["weight"] * (
                net(gross + r[level], pa.TAX_2024_MERGED)
                - net(gross, pa.TAX_2024_MERGED)
            )
        out[level] = float(gain / N)
    return out


def history(paths, cfg):
    from tools.v4_reconcile import read_activity, validate_pool

    snap = pr.OfficialSnapshot(draws_csv=paths["draws"], levels_csv=paths["levels"])
    left, right = cfg["issues"]
    if (
        not snap.ok
        or len(snap.draws) != len(snap.issues)
        or not set(range(left - 1, right + 1)) <= set(snap.issues)
    ):
        raise ValueError("Incomplete snapshot")
    activity = read_activity(Path(paths["activity"]), snap)
    result = []
    for issue in range(left, right + 1):
        validate_pool(snap, issue)
        active = activity[issue]
        if active and active != set(LEVELS) - FLOATS:
            raise ValueError("Partial campaign requires separate cell")
        high = snap.pool_before(issue) >= pr.ERA3_POOL_THRESHOLD
        cell = "ABCD"[int(high) + 2 * bool(active)]
        tax = pa.resolve_tax_policy(issue, snap)[0]
        if tax != pa.TAX_2024_MERGED:
            raise ValueError("Unknown tax")
        grid = settlement_grid(issue, snap, active, tax)
        result.append((cell, grid))
    return result


def audit(groups, cfg, smoke=False):
    margins, states, gains, cells = [], [], [], {}
    for cell, rows in groups:
        issue = rows[0]["issue"]
        rec = summary(rows)
        if rec["break_even"] != D(cfg["gross_break_even"]["ABCD".index(cell)]):
            raise ArithmeticError(f"Fixed award mismatch {issue}")
        margins.append(dict(issue=issue, cell=cell, **rec))
        states.extend(rows)
        gains.append(dict(issue=issue, cell=cell, **sensitivity(rows)))
    for index, cell in enumerate("ABCD"):
        group = [row for row in margins if row["cell"] == cell]
        if not group and smoke:
            continue
        if not smoke and len(group) != cfg["counts"][index]:
            raise ValueError(f"Wrong period count {cell}")
        known = [r for r in group if r["profit"] is not None]
        values = [r["profit"] for r in known]
        cells[cell] = dict(
            n=len(group),
            identified=len(known),
            unknown=[r["issue"] for r in group if r["profit"] is None],
            best=max(values, default=None),
            worst=min(values, default=None),
            mean=sum(values) / len(values) if values else None,
            nonnegative=sum(x >= 0 for x in values),
            fixed_gap=group[0]["fixed_gap"],
            threshold=group[0]["break_even"],
        )
    return margins, states, gains, cells
