# -*- coding: utf-8 -*-
"""Lens-3 independent re-derivation.

Recomputes, from the raw official draw CSV only (no import of prize_rules.py,
no import of the V3 tools/ modules):

  * the era3 fixed-prize tier (base / high) rule and its trigger variable,
  * the 2026 bonus (派奖) window,
  * per-issue scenario expected net profit of ONE 5+12 group (66 bets, 132 CNY)
    under the uniform front-hit distribution, using that issue's ACTUAL
    floating prizes (一等/二等) plus that issue's fixed-prize cell and tax,
  * cell counts, best issue, and the a+20b series.

Rule facts are re-typed here from the published rule text + verified against
the official per-level CSV (which levels even exist) - not imported.
"""
import json
import math
import os
from itertools import combinations

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(BASE))
DATA = os.path.join(
    REPO, "outputs",
    "2026-10-13_5plus12_profitability_verification", "data")
DRAWS = os.path.join(DATA, "official_dlt_draws.csv")
LEVELS = os.path.join(DATA, "official_dlt_prize_levels.csv")

# ---------------------------------------------------------------- rules (own)
# era3 (2026-02-02, issue 26014+): 7 levels, (front_hit, back_hit) -> level.
ERA3_LEVELS = {
    "一等奖": [(5, 2)],
    "二等奖": [(5, 1)],
    "三等奖": [(5, 0), (4, 2)],
    "四等奖": [(4, 1)],
    "五等奖": [(4, 0), (3, 2)],
    "六等奖": [(3, 1), (2, 2)],
    "七等奖": [(3, 0), (2, 1), (1, 2), (0, 2)],
}
ERA3_BASE = {"三等奖": 5000, "四等奖": 300, "五等奖": 150, "六等奖": 15, "七等奖": 5}
ERA3_HIGH = {"三等奖": 6666, "四等奖": 380, "五等奖": 200, "六等奖": 18, "七等奖": 7}
POOL_THRESHOLD = 800_000_000
BONUS_LO, BONUS_HI = 26050, 26066           # calendar claim
BONUS_MULT = {"三等奖": 1.5, "四等奖": 1.5, "五等奖": 1.5, "六等奖": 1.5, "七等奖": 2.0}
BACK_HITS = {2: 1, 1: 20, 0: 45}            # back-all-12 => 66 tickets
COST = 132
TAX_FREE = 10000
TAX_RATE = 0.20
START_ISSUE = 26014

FRONT_P = {}
for f in range(6):
    FRONT_P[f] = math.comb(5, f) * math.comb(30, 5 - f) / math.comb(35, 5)


def ticket_table(a1, a2, fixed):
    """(front_hit, back_hit) -> per-ticket amount, for one issue."""
    t = {}
    for lvl, conds in ERA3_LEVELS.items():
        if lvl == "一等奖":
            amt = a1
        elif lvl == "二等奖":
            amt = a2
        else:
            amt = fixed[lvl]
        for c in conds:
            t[c] = amt
    return t


def group_payoff(front_hit, table):
    return sum(n * table.get((front_hit, bh), 0) for bh, n in BACK_HITS.items())


def issue_metrics(a1, a2, fixed):
    """Uniform-front scenario: E[gross], E[net after tax], E[tax]."""
    tbl = ticket_table(a1, a2, fixed)
    pay = {f: group_payoff(f, tbl) for f in range(6)}
    e_gross = sum(FRONT_P[f] * pay[f] for f in range(6))
    e_tax = sum(FRONT_P[f] * (TAX_RATE * pay[f] if pay[f] > TAX_FREE else 0.0)
                for f in range(6))
    return {"pay_by_front_hit": pay, "E_gross": e_gross, "E_tax": e_tax,
            "E_net": e_gross - e_tax - COST}


def main():
    d = pd.read_csv(DRAWS).sort_values("issue").reset_index(drop=True)
    # pool BEFORE the draw of issue i == pool AFTER the previous draw
    d["pool_before"] = d["pool_after"].shift(1)
    d["prev_issue"] = d["issue"].shift(1)

    lv = pd.read_csv(LEVELS)
    lv3 = lv[lv["issue"] >= START_ISSUE]

    # --- check A: do the observed fixed amounts follow pool_before >= 8e8 ?
    e3 = d[d["issue"] >= START_ISSUE].copy()
    e3["tier_by_pool_before"] = ["high" if p >= POOL_THRESHOLD else "base"
                                 for p in e3["pool_before"]]
    e3["tier_by_pool_after"] = ["high" if p >= POOL_THRESHOLD else "base"
                                for p in e3["pool_after"]]
    e3["tier_observed"] = ["high" if c == 6666 else "base"
                           for c in e3["amt_三等奖"]]
    mis_before = int((e3["tier_by_pool_before"] != e3["tier_observed"]).sum())
    mis_after = int((e3["tier_by_pool_after"] != e3["tier_observed"]).sum())

    # --- check B: bonus window straight from the official per-level file
    lv3b = lv3[lv3["level"].str.contains("派奖")].copy()
    lv3b["top"] = lv3b["level"].str.replace("派奖", "")
    bonus_issues = sorted(lv3b["issue"].unique().tolist())
    # observed multiplier = (base + bonus)/base for each level & issue
    base_rows = lv3[~lv3["level"].str.contains("派奖|追加")].set_index(["issue", "level"])
    mult_rows = []
    for r in lv3b.itertuples():
        key = (r.issue, r.top)
        if key not in base_rows.index:
            continue
        b = float(base_rows.loc[key, "stake_amount"])
        mult_rows.append({"issue": int(r.issue), "level": r.top,
                          "base": b, "bonus": float(r.stake_amount),
                          "mult": float(r.stake_amount) / b if b else None})
    mult_df = pd.DataFrame(mult_rows)
    mult_summary = (mult_df.groupby("level")["mult"]
                    .agg(["min", "max", "count"]).to_dict("index")) if len(mult_df) else {}

    # --- check C: level-condition sanity vs official winner counts
    sanity = []
    for r in e3.itertuples():
        if not r.sale or pd.isna(r.sale):
            continue
        nbet = float(r.sale) / 2.0
        pred = {
            "三等奖": nbet * (FRONT_P[5] * 45 + FRONT_P[4] * 1) / 66,
            "五等奖": nbet * (FRONT_P[4] * 45 + FRONT_P[3] * 1) / 66,
            "六等奖": nbet * (FRONT_P[3] * 20 + FRONT_P[2] * 1) / 66,
            "七等奖": nbet * (FRONT_P[3] * 45 + FRONT_P[2] * 20
                            + FRONT_P[1] * 1 + FRONT_P[0] * 1) / 66,
        }
        obs = {"三等奖": r._asdict()["amt_三等奖"], }
        row = {"issue": int(r.issue), "nbet": nbet}
        for k, v in pred.items():
            col = d.columns[d.columns.str.contains(k) & d.columns.str.startswith("cnt_")]
            o = float(r._asdict()[col[0]]) if len(col) else float("nan")
            row[k + "_pred"] = v
            row[k + "_obs"] = o
            row[k + "_rel"] = (v - o) / o if o else None
        sanity.append(row)
    san = pd.DataFrame(sanity)
    san_rel = {c: float(san[c].abs().median()) for c in san.columns
               if c.endswith("_rel")}

    # --- main computation -------------------------------------------------
    rows = []
    for r in e3.itertuples():
        issue = int(r.issue)
        a1 = float(r._asdict()["amt_一等奖"])
        a2 = float(r._asdict()["amt_二等奖"])
        tier = r.tier_by_pool_before
        fixed = dict(ERA3_HIGH if tier == "high" else ERA3_BASE)
        in_window = BONUS_LO <= issue <= BONUS_HI
        has_bonus_rows = issue in set(bonus_issues)
        if in_window:
            fixed = {k: v * BONUS_MULT[k] for k, v in fixed.items()}
        m = issue_metrics(a1, a2, fixed)
        rows.append({
            "issue": issue, "draw_date": r.draw_date,
            "pool_before": None if pd.isna(r.pool_before) else float(r.pool_before),
            "prev_issue": None if pd.isna(r.prev_issue) else int(r.prev_issue),
            "tier": tier, "in_bonus_window": bool(in_window),
            "bonus_rows_in_official": bool(has_bonus_rows),
            "cell": ("C" if tier == "high" else "A") if not in_window
                    else ("D" if tier == "high" else "B"),
            "a1": a1, "a2": a2, "a_plus_20b": a1 + 20 * a2,
            "E_gross": m["E_gross"], "E_tax": m["E_tax"], "E_net": m["E_net"],
            "pay_f5": m["pay_by_front_hit"][5], "pay_f4": m["pay_by_front_hit"][4],
        })
    res = pd.DataFrame(rows)

    cell_counts = res["cell"].value_counts().to_dict()
    pos = res[res["E_net"] > 0]
    best = res.loc[res["E_net"].idxmax()]
    best_ap20b = res.loc[res["a_plus_20b"].idxmax()]

    # --- last 718 issues a+20b max ---------------------------------------
    recent = d[d["issue"] >= 22000].copy()
    recent["a_plus_20b"] = recent["amt_一等奖"] + 20 * recent["amt_二等奖"]
    n_recent = len(recent)

    # --- alternative tier rule (current-issue pool_after) -----------------
    rows_alt = []
    for r in e3.itertuples():
        issue = int(r.issue)
        a1 = float(r._asdict()["amt_一等奖"])
        a2 = float(r._asdict()["amt_二等奖"])
        tier = r.tier_by_pool_after           # <-- different trigger variable
        fixed = dict(ERA3_HIGH if tier == "high" else ERA3_BASE)
        in_window = BONUS_LO <= issue <= BONUS_HI
        if in_window:
            fixed = {k: v * BONUS_MULT[k] for k, v in fixed.items()}
        m = issue_metrics(a1, a2, fixed)
        rows_alt.append({"issue": issue, "tier_alt": tier,
                         "cell_alt": ("C" if tier == "high" else "A") if not in_window
                         else ("D" if tier == "high" else "B"),
                         "E_net_alt": m["E_net"]})
    alt = pd.DataFrame(rows_alt)
    alt_counts = alt["cell_alt"].value_counts().to_dict()

    # --- bonus window variants -------------------------------------------
    variants = {}
    for name, win in [("calendar_26050_26066", (BONUS_LO, BONUS_HI)),
                      ("official_rows", (min(bonus_issues), max(bonus_issues))
                       if bonus_issues else (0, -1))]:
        rr = []
        for r in e3.itertuples():
            issue = int(r.issue)
            a1 = float(r._asdict()["amt_一等奖"])
            a2 = float(r._asdict()["amt_二等奖"])
            tier = r.tier_by_pool_before
            fixed = dict(ERA3_HIGH if tier == "high" else ERA3_BASE)
            inw = win[0] <= issue <= win[1]
            if inw:
                fixed = {k: v * BONUS_MULT[k] for k, v in fixed.items()}
            m = issue_metrics(a1, a2, fixed)
            rr.append({"issue": issue, "inw": inw, "tier": tier, "E_net": m["E_net"]})
        v = pd.DataFrame(rr)
        variants[name] = {
            "window": list(win),
            "n_in_window": int(v["inw"].sum()),
            "n_positive": int((v["E_net"] > 0).sum()),
            "best_issue": int(v.loc[v["E_net"].idxmax(), "issue"]),
            "best_E_net": float(v["E_net"].max()),
            "cells": v.assign(cell=["D" if (h and w) else "C" if h else
                                    "B" if w else "A"
                                    for h, w in zip(v["tier"] == "high", v["inw"])]
                             )["cell"].value_counts().to_dict(),
        }

    out = {
        "n_era3_issues": int(len(e3)),
        "issue_range": [int(e3["issue"].min()), int(e3["issue"].max())],
        "tier_rule_check": {
            "using_pool_before": {"mismatch_vs_official_fixed_amount": mis_before},
            "using_pool_after": {"mismatch_vs_official_fixed_amount": mis_after},
        },
        "bonus_window_from_official_level_rows": {
            "issues": [int(x) for x in bonus_issues],
            "n": len(bonus_issues),
            "level_multipliers": {k: {kk: (None if vv is None else float(vv))
                                      for kk, vv in v.items()}
                                  for k, v in mult_summary.items()},
        },
        "level_condition_sanity_rel_median_err": san_rel,
        "FRONT_HIT_PROBS": FRONT_P,
        "main": {
            "cell_counts": {k: int(v) for k, v in cell_counts.items()},
            "n_positive_E_net": int(len(pos)),
            "positive_issues": pos["issue"].astype(int).tolist(),
            "best_issue": int(best["issue"]),
            "best_cell": best["cell"],
            "best_a_plus_20b": float(best["a_plus_20b"]),
            "best_E_net": float(best["E_net"]),
            "max_a_plus_20b_issue": int(best_ap20b["issue"]),
            "max_a_plus_20b_over_era3": float(best_ap20b["a_plus_20b"]),
            "min_E_net": float(res["E_net"].min()),
            "median_E_net": float(res["E_net"].median()),
        },
        "alt_tier_rule_pool_after": {
            "cell_counts": {k: int(v) for k, v in alt_counts.items()},
            "n_positive": int((alt["E_net_alt"] > 0).sum()),
        },
        "recent_window": {
            "n_issues_ge_22000": int(n_recent),
            "first_issue": int(recent["issue"].min()),
            "last_issue": int(recent["issue"].max()),
            "max_a_plus_20b": float(recent["a_plus_20b"].max()),
            "max_a_plus_20b_issue": int(recent.loc[recent["a_plus_20b"].idxmax(),
                                                   "issue"]),
        },
        "bonus_variants": variants,
    }

    with open(os.path.join(BASE, "indep_lens3_result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    res.to_csv(os.path.join(BASE, "indep_lens3_per_issue.csv"),
               index=False, encoding="utf-8-sig")

    # ---------------------------------------------------------- evidence
    print("=== era3 issues:", len(e3), e3["issue"].min(), "-", e3["issue"].max())
    print("=== tier rule check (trigger = pool BEFORE draw = prev pool_after)")
    print("   mismatches vs official fixed amount, pool_before rule :", mis_before)
    print("   mismatches vs official fixed amount, pool_after  rule :", mis_after)
    print("=== bonus rows present in official per-level file:")
    print("   issues:", bonus_issues[:5], "...", bonus_issues[-5:] if len(bonus_issues) > 5 else "")
    print("   n =", len(bonus_issues), " range:", (min(bonus_issues), max(bonus_issues)) if bonus_issues else None)
    for k, v in mult_summary.items():
        print("   multiplier", k, {kk: (round(vv, 4) if vv is not None else None) for kk, vv in v.items()})
    print("=== level-condition sanity (median |rel err| of predicted vs official counts)")
    for k, v in san_rel.items():
        print("   ", k, round(v, 4))
    print("=== FRONT hit probabilities (uniform):", {k: round(v, 6) for k, v in FRONT_P.items()})
    print("=== main result")
    print("   cells:", out["main"]["cell_counts"])
    print("   n_positive:", out["main"]["n_positive_E_net"], out["main"]["positive_issues"])
    print("   best:", out["main"]["best_issue"], out["main"]["best_cell"],
          "a+20b =", f'{out["main"]["best_a_plus_20b"]:,.0f}',
          "E_net =", round(out["main"]["best_E_net"], 4))
    print("   max a+20b in era3:", f'{out["main"]["max_a_plus_20b_over_era3"]:,.0f}',
          "at", out["main"]["max_a_plus_20b_issue"])
    print("=== alt tier rule (pool_after of the SAME issue)")
    print("   cells:", out["alt_tier_rule_pool_after"]["cell_counts"],
          "n_positive:", out["alt_tier_rule_pool_after"]["n_positive"])
    print("=== last-718 check")
    print("   n issues >= 22000:", out["recent_window"]["n_issues_ge_22000"],
          out["recent_window"]["first_issue"], "->", out["recent_window"]["last_issue"])
    print("   max a+20b:", f'{out["recent_window"]["max_a_plus_20b"]:,.0f}',
          "at", out["recent_window"]["max_a_plus_20b_issue"])
    print("=== bonus variants")
    for k, v in variants.items():
        print("  ", k, v)


if __name__ == "__main__":
    main()
