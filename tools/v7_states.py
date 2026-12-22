"""Replay frozen V6 settlements and establish the threshold for merging safe paths."""

import hashlib
import json
from collections import Counter
from decimal import Decimal
from math import comb
from pathlib import Path

from tools.v5_baseline import read_csv, verify
from tools.v6_margin import BACK, history

CFG = Path("configs/v7_budget.json")
STATES = Path("outputs/v6/v6-01/states.csv")
COST = 13200
DEN = comb(35, 5)
WEIGHTS = tuple(comb(5, k) * comb(30, 5 - k) for k in range(6))


def protocol():
    raw = CFG.read_bytes().replace(b"\r\n", b"\n")
    if (
        hashlib.sha256(raw).hexdigest()
        != "4184d0fe01e2c977fe8d5aa03d890282588c45d77027cc3ed839f63eb0041228"
    ):
        raise ValueError("V7 protocol changed")
    return json.loads(raw)


def paths():
    src = json.loads(Path("configs/v4_audit.json").read_bytes())["inputs"]
    return {k: src[k] for k in ("draws", "levels", "activity")}


def inputs(config):
    files = dict(config["inputs"])
    for p, h in files.items():
        verify(p, h)
    for p, h in paths().values():
        verify(p, h)
        files[p] = h
    return files


def cents(amount):
    value = amount * 100
    if value != int(value) or value < 0:
        raise ValueError("Invalid award or fractional cent")
    return int(value)


def check_floor(rewards, horizon):
    if len(rewards) != 6 or horizon < 1 or any(type(c) is not int or c < 0 for c in rewards):
        raise ValueError("Invalid settlement")
    margin = min(rewards[4:]) - horizon * COST
    if margin <= 0:
        raise ValueError("Cannot merge high payouts")
    return margin


def verify_row(row, old):
    if set(row) != set(old) or row.get("missing") or old.get("missing"):
        raise ValueError("Missing award")
    for k, v in row.items():
        if k != "missing" and (v is None or not old[k] or Decimal(old[k]) != v):
            raise ValueError(f"Settlement mismatch in {k}")


def load_states(config):
    inputs(config)
    files = {k: v[0] for k, v in paths().items()}
    dates = {int(r["issue"]): r["draw_date"] for r in read_csv(files["draws"])}
    baseline = read_csv(STATES)
    groups = history(files, config)
    n = config["horizon"]
    if (
        len(baseline) != 6 * n
        or len(groups) != n
        or sum(WEIGHTS) != DEN
        or BACK != ((2, 1), (1, 20), (0, 45))
    ):
        raise ValueError("Incomplete states")
    counts = Counter(cell for cell, _ in groups)
    if [counts[c] for c in "ABCD"] != config["counts"]:
        raise ValueError("Wrong cell counts")
    fixed, reference, checks, representatives = [], [], [], {}
    for index, (cell, rows) in enumerate(groups):
        issue = config["issues"][0] + index
        if len(rows) != 6:
            raise ValueError("Missing state")
        for k, row in enumerate(rows):
            verify_row(row, baseline[6 * index + k])
            if (row["issue"], row["k"], row["weight"]) != (issue, k, WEIGHTS[k]):
                raise ValueError("State ordering")
        amounts = tuple(cents(r["fixed_total_net"]) for r in rows)
        paid = tuple(cents(r["net"]) for r in rows)
        if (
            amounts[:5] != paid[:5]
            or paid[5] < amounts[5]
            or rows[5]["三等奖"] != 45
            or rows[5]["fixed"] + rows[5]["bonus"] <= 10000
        ):
            raise ValueError("Invalid lower bound or tax regime")
        if representatives.setdefault(cell, amounts) != amounts:
            raise ValueError("Unstable fixed awards")
        margin = check_floor(amounts, n)
        fixed.append(amounts)
        reference.append(paid)
        for k in range(6):
            checks.append(
                dict(
                    issue=issue,
                    date=dates[issue],
                    cell=cell,
                    eligible=cell in "CD",
                    active="3-7" if cell in "CD" else "none",
                    k=k,
                    weight=WEIGHTS[k],
                    floor_net_cents=amounts[k],
                    published_net_cents=paid[k],
                    horizon=n,
                    min_surplus_cents=margin,
                )
            )
    return dict(fixed=fixed, reference=reference, representatives=representatives, checks=checks)
