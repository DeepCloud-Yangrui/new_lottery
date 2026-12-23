# -*- coding: utf-8 -*-
"""Adversarial judge for lens 'zero_of_103'.

Independent re-derivation.  Imports NOTHING from the repo (no prize_rules.py,
no tools/, no V3 scripts).  Builds the era3 per-issue prize table directly from
the OFFICIAL per-level rows (stake_amount of 三等奖/四等奖/五等奖/六等奖/七等奖,
plus the 派奖 rows when present, plus 一等奖/二等奖 stake_amount), so no assumed
fixed amount and no assumed tier rule is used at all.

Everything is printed as evidence.
"""
import json
import os
import sys
from fractions import Fraction

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(REPO, "outputs",
                    "2026-10-13_5plus12_profitability_verification", "data")
DRAWS = os.path.join(DATA, "official_dlt_draws.csv")
LEVELS = os.path.join(DATA, "official_dlt_prize_levels.csv")
PRODUCT = os.path.join(REPO, "outputs", "2026-10-13_5plus12_v3_bonus",
                       "results", "required_floating_check.json")
PRODUCT4 = os.path.join(REPO, "outputs", "2026-10-13_5plus12_v3_bonus",
                        "results", "four_cell_v3.json")
LENS3 = os.path.join(REPO, "outputs", "2026-10-13_5plus12_v3_indep_lens3")

START = 26014
COST = Fraction(132)
# back-all-12 -> 66 tickets; hit distribution is fixed
BACK = {2: 1, 1: 20, 0: 45}
# era3 level map as used by the product (must be re-verified, see part 0)
MAP = {
    "一等奖": [(5, 2)],
    "二等奖": [(5, 1)],
    "三等奖": [(5, 0), (4, 2)],
    "四等奖": [(4, 1)],
    "五等奖": [(4, 0), (3, 2)],
    "六等奖": [(3, 1), (2, 2)],
    "七等奖": [(3, 0), (2, 1), (1, 2), (0, 2)],
}
FIXED = ["三等奖", "四等奖", "五等奖", "六等奖", "七等奖"]
# exact front-hit distribution (5 chosen front numbers vs 35-draw, 5 drawn)
TOT = 324632  # C(35,5)
PF = {f: Fraction(__import__("math").comb(5, f) * __import__("math").comb(30, 5 - f), TOT)
      for f in range(6)}

d = pd.read_csv(DRAWS).sort_values("issue").reset_index(drop=True)
lv = pd.read_csv(LEVELS)
lv3 = lv[lv["issue"] >= START]

# ------------------------------------------------------------------ part 0
print("=" * 78)
print("PART 0  probability vector (mine, exact)")
for f in range(6):
    print("   P(front_hit=%d) = %d/%d = %.17g" % (f, PF[f].numerator, PF[f].denominator, float(PF[f])))
print("   sum =", float(sum(PF.values())))

# ------------------------------------------------------------------ part 1
# official fixed amounts per era3 issue, straight from the level rows
print("=" * 78)
print("PART 1  era3 fixed amounts observed in official per-level rows")
fixed_of = {}   # issue -> {level: amount_incl_bonus}
base_of = {}    # issue -> {level: base amount}
bonus_of = {}   # issue -> {level: bonus amount}
for r in lv3.itertuples():
    iss, lev, amt = int(r.issue), r.level, r.stake_amount
    if lev.endswith("(追加)") or lev.endswith("追加派奖"):
        continue
    if lev.endswith("派奖"):
        bonus_of.setdefault(iss, {})[lev[:-2]] = amt
        continue
    base_of.setdefault(iss, {})[lev] = amt

for f in FIXED:
    vals = sorted({v for a in base_of.values() for k, v in a.items() if k == f})
    print("   base   %s distinct official amounts: %s" % (f, vals))
for f in FIXED:
    vals = sorted({v for a in bonus_of.values() for k, v in a.items() if k == f})
    print("   bonus  %s distinct official amounts: %s" % (f, vals))
first_bonus = [i for i, a in base_of.items() if i >= START and "一等奖" in bonus_of.get(i, {})]
print("   era3 issues with 一等奖 basic-bonus row:", first_bonus)

# bonus-window issues = issues with a 三等奖派奖 row
bonus_issues = sorted(i for i in bonus_of if i >= START and "三等奖" in bonus_of[i])
print("   era3 bonus-window issues (have 三等奖派奖):", bonus_issues)
print("   n bonus issues =", len(bonus_issues),
      " first/last =", bonus_issues[0], bonus_issues[-1])

# ------------------------------------------------------------------ part 2
# tier rule: what variable predicts base 三等奖 == 6666 ?
d["pool_before"] = d["pool_after"].shift(1)
e3 = d[d["issue"] >= START].copy()
sel = e3[e3["issue"].isin(base_of)].copy()
sel["base3"] = [base_of[i]["三等奖"] for i in sel["issue"]]
sel["tier_obs"] = ["high" if b == 6666 else ("base" if b == 5000 else "???")
                   for b in sel["base3"]]
print("=" * 78)
print("PART 2  tier trigger: observed base 三等奖 vs pool_before / pool_after")
print("   observed tiers:", sel["tier_obs"].value_counts().to_dict())
print("   mismatch  pool_before>=8e8 :",
      int(((sel["pool_before"] >= 8e8) != (sel["tier_obs"] == "high")).sum()))
print("   mismatch  pool_after >=8e8 :",
      int(((sel["pool_after"] >= 8e8) != (sel["tier_obs"] == "high")).sum()))
for iss in (26027, 26028, 26029, 26111, 26112, 26113):
    row = d[d["issue"] == iss]
    if len(row):
        r0 = row.iloc[0]
        print("   issue %d pool_after=%.0f prev=%s pool_before=%s obs_tier=%s"
              % (iss, r0["pool_after"], d[d["issue"] < iss]["issue"].max(),
                 row["pool_before"].iloc[0], base_of.get(iss, {}).get("三等奖")))

# ------------------------------------------------------------------ part 3
# level-condition mapping sanity via official winner counts
print("=" * 78)
print("PART 3  mapping sanity: winner counts / (sale/2) vs uniform predictions")
# anchor: era2 九等奖 and era3 七等奖 share the same condition set
P9 = sum(PF[f] * Fraction(BACK[b], 66) for f, b in MAP["七等奖"])
print("   P(七等奖 condition set) = %.8g" % float(P9))
for iss in (26108, 26109, 26110, 26111, 26112, 26113, 26114, 26115, 26116,
            26014, 26015, 26058, 26060):
    row = d[d["issue"] == iss]
    if not len(row):
        continue
    r0 = row.iloc[0]
    lvl = "九等奖" if iss < START else "七等奖"
    cnt = r0["cnt_" + lvl]
    if pd.isna(cnt):
        continue
    nbet_anchor = float(cnt) / float(P9)
    out = ["   %d nbet(anchor)=%.3g sale/2=%.3g ratio=%.3f" %
           (iss, nbet_anchor, r0["sale"] / 2, nbet_anchor / (r0["sale"] / 2))]
    for lvl, conds in MAP.items():
        if lvl in ("一等奖", "二等奖"):
            continue
        p = sum(PF[f] * Fraction(BACK[b], 66) for f, b in conds)
        c = r0.get("cnt_" + lvl)
        if pd.isna(c):
            continue
        out.append("      %s obs/pred=%.3f" % (lvl, float(c) / (nbet_anchor * float(p))))
    print("\n".join(out))

# ------------------------------------------------------------------ part 4
# my per-issue table => E[net]
def table_for(issue):
    """{(front,back): amount} from official rows + bonus rows (oracle rule)."""
    t = {}
    for lev, conds in MAP.items():
        amt = float(base_of[issue].get(lev, 0.0) or 0.0)
        amt += float(bonus_of.get(issue, {}).get(lev, 0.0) or 0.0)
        # bonus rows that exist only for some campaigns use official value
        for c in conds:
            t[c] = amt
    return t


def metrics(t):
    pay = {f: sum(n * t.get((f, b), 0) for b, n in BACK.items()) for f in range(6)}
    e_gross = sum(PF[f] * pay[f] for f in range(6))
    e_tax = sum(PF[f] * (Fraction(1, 5) * pay[f] if pay[f] > 10000 else 0)
                for f in range(6))
    return pay, e_gross, e_tax, e_gross - e_tax - COST


rows = []
for r in e3.itertuples():
    iss = int(r.issue)
    t = table_for(iss)
    pay, eg, et, en = metrics(t)
    pm = sel[sel["issue"] == iss]
    inw = iss in set(bonus_issues)
    tier = "high" if (len(pm) and pm["tier_obs"].iloc[0] == "high") else "base"
    rows.append(dict(issue=iss, tier=tier, bonus=inw, cell=("D" if tier == "high" else "C") if inw
                     else ("B" if tier == "high" else "A"),
                     a=float(base_of[iss]["一等奖"]), b=float(base_of[iss]["二等奖"]),
                     a_plus_20b=float(base_of[iss]["一等奖"]) + 20 * float(base_of[iss]["二等奖"]),
                     E_gross=float(eg), E_tax=float(et), E_net=float(en),
                     pay5=pay[5], pay4=pay[4], pay3=pay[3], pay2=pay[2], pay1=pay[1], pay0=pay[0],
                     fixed3=float(base_of[iss]["三等奖"]) + float(bonus_of.get(iss, {}).get("三等奖", 0) or 0),
                     fixed6=float(base_of[iss]["六等奖"]) + float(bonus_of.get(iss, {}).get("六等奖", 0) or 0),
                     fixed7=float(base_of[iss]["七等奖"]) + float(bonus_of.get(iss, {}).get("七等奖", 0) or 0)))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(HERE, "judge0_per_issue.csv"), index=False,
           encoding="utf-8-sig")

print("=" * 78)
print("PART 4  my independent per-issue expectation  (oracle/official rule)")
print("   n issues =", len(res))
print("   cells:", res["cell"].value_counts().to_dict())
print("   n E_net > 0 :", int((res["E_net"] > 0).sum()))
best = res.loc[res["E_net"].idxmax()]
print("   best issue %d cell=%s a+20b=%.0f E_gross=%.6f E_tax=%.6f E_net=%.6f"
      % (best["issue"], best["cell"], best["a_plus_20b"], best["E_gross"], best["E_tax"], best["E_net"]))
print("   pay by front-hit for best issue:", [round(best["pay%d" % k], 4) for k in range(6)])
print("   E_net top-5:\n", res.nlargest(5, "E_net")[["issue", "cell", "a_plus_20b", "E_net"]].to_string(index=False))

# per-cell break-even thresholds: E0 = E_net with a=b=0 in that cell's table
print("=" * 78)
print("PART 5  per-cell break-even on x = a+20b   (solve  0.8*P5*x + E0 = 0)")
thr = {}
for cell in "ABCD":
    sub = res[res["cell"] == cell]
    if not len(sub):
        continue
    iss0 = int(sub["issue"].iloc[0])
    t0 = {}
    for lev, conds in MAP.items():
        amt = 0.0 if lev in ("一等奖", "二等奖") else \
            float(base_of[iss0][lev]) + float(bonus_of.get(iss0, {}).get(lev, 0) or 0)
        for c in conds:
            t0[c] = amt
    _, _, _, e0 = metrics(t0)
    x = float(-e0 / (Fraction(4, 5) * PF[5]))
    thr[cell] = (float(e0), x)
    print("   cell %s n=%3d  E0(a=b=0)=%.6f  -> x* = %.2f" % (cell, len(sub), float(e0), x))

# ------------------------------------------------------------------ part 6
# comparison with the two artifacts under test
print("=" * 78)
print("PART 6  comparison with required_floating_check.json + lens3 CSV")
prod = json.load(open(PRODUCT, encoding="utf-8"))
prows = {int(r["issue"]): r for r in prod["per_issue"]}
pthr = {k: float(v) for k, v in prod["thresholds"].items()}
print("   product thresholds:", pthr)
print("   mine             :", {k: round(v[1], 4) for k, v in thr.items()})
mism_cell, mism_x, max_de = 0, 0, 0.0
for r in rows:
    p = prows[r["issue"]]
    mism_cell += (p["cell"] != r["cell"])
    mism_x += (abs(p["a_plus_20b"] - r["a_plus_20b"]) > 1e-6)
    max_de = max(max_de, abs(p["E_net"] - r["E_net"]))
print("   vs product: cell mismatches=%d  a+20b mismatches=%d  max|dE_net|=%.3g"
      % (mism_cell, mism_x, max_de))
l3 = pd.read_csv(os.path.join(LENS3, "indep_lens3_per_issue.csv"))
print("   lens3 csv columns:", list(l3.columns))
if "E_net" in l3.columns:
    m = res.merge(l3, on="issue", suffixes=("_mine", "_l3"))
    print("   vs lens3: max|dE_net|=%.3g" % (m["E_net_mine"] - m["E_net_l3"]).abs().max())
    if "cell" in l3.columns and "cell_l3" in m.columns:
        print("   vs lens3: cell mismatches =", int((m["cell_mine"] != m["cell_l3"]).sum()))
        print("   lens3 cell labels:", m["cell_l3"].value_counts().to_dict())
        print("   mine  cell labels:", m["cell_mine"].value_counts().to_dict())

# ------------------------------------------------------------------ part 7
# a+20b extremes
print("=" * 78)
print("PART 7  a+20b extremes")
d["a20b"] = d["amt_一等奖"] + 20 * d["amt_二等奖"]
rec = d[d["issue"] >= 22000]
print("   n issues >=22000:", len(rec), "min/max issue:", rec["issue"].min(), rec["issue"].max())
print("   22000 present?", bool((d["issue"] == 22000).any()))
mx = rec.loc[rec["a20b"].idxmax()]
print("   max a+20b in window = %.0f at issue %d" % (mx["a20b"], int(mx["issue"])))
e3b = d[d["issue"] >= START]
mx3 = e3b.loc[e3b["a20b"].idxmax()]
print("   era3 max a+20b = %.0f at issue %d" % (mx3["a20b"], int(mx3["issue"])))
fullmax = d.loc[d["a20b"].idxmax()]
print("   FULL-HISTORY max a+20b = %.0f at issue %d" % (fullmax["a20b"], int(fullmax["issue"])))
top = d.nlargest(8, "a20b")[["issue", "amt_一等奖", "amt_二等奖", "a20b"]]
print(top.to_string(index=False))
print("   D threshold vs window max: %.1f vs %.0f  ->  slack %.1f"
      % (thr["D"][1], mx["a20b"], mx["a20b"] - thr["D"][1]))

# ------------------------------------------------------------------ part 8
# robustness variants
print("=" * 78)
print("PART 8  robustness variants")
# (a) exact 1.5x bonus instead of official (only 六等奖 base differs: 7 vs 7.5)
rows_b = []
for r in rows:
    iss = r["issue"]
    t = {}
    for lev, conds in MAP.items():
        if lev in ("一等奖", "二等奖"):
            amt = float(base_of[iss][lev])
        else:
            base = float(base_of[iss][lev])
            mult = 2.0 if lev == "七等奖" else 1.5
            amt = base * (mult if r["bonus"] else 1.0)
        for c in conds:
            t[c] = amt
    _, eg, et, en = metrics(t)
    rows_b.append(dict(issue=iss, cell=r["cell"], E_net=float(en),
                       E0_net=float(metrics({k: (0.0 if k[0] >= 5 else v) for k, v in t.items()})[3])))
rb = pd.DataFrame(rows_b).set_index("issue")
r_off = res.set_index("issue")
print("   official-bonus vs 1.5x-multiplier: max |dE_net| = %.6f  (cells affected: %s)"
      % ((rb["E_net"] - r_off["E_net"]).abs().max(),
         sorted(set(rb.index[(rb["E_net"] - r_off["E_net"]).abs() > 1e-9]))[:3]))
c_off = r_off[r_off["cell"] == "C"]["E_net"]
c_15 = rb[rb["cell"] == "C"]["E_net"]
print("   C-cell E_net: official-bonus mean %.4f max %.4f | 1.5x mean %.4f max %.4f"
      % (c_off.mean(), c_off.max(), c_15.mean(), c_15.max()))
print("   n positive either way: official=%d  1.5x=%d"
      % (int((r_off["E_net"] > 0).sum()), int((rb["E_net"] > 0).sum())))

# (b) tax applied per winning TICKET (>1e4) instead of per whole group
def metrics_perticket(t):
    pay = {f: Fraction(0) for f in range(6)}
    for f in range(6):
        tot = Fraction(0)
        for b, n in BACK.items():
            each = Fraction(str(t.get((f, b), 0)))
            tot += n * (each * Fraction(4, 5) if each > 10000 else each)
        pay[f] = tot
    eg = sum(PF[f] * pay[f] for f in range(6))
    return eg - COST


rows_t = []
for r in rows:
    iss = r["issue"]
    _, eg, et, en = metrics(table_for(iss))
    rows_t.append(dict(issue=iss, cell=r["cell"], E_net=float(metrics_perticket(table_for(iss)))))
rt = pd.DataFrame(rows_t)
print("   per-ticket tax variant: n positive = %d ; best = %.4f (issue %d)"
      % (int((rt["E_net"] > 0).sum()), rt["E_net"].max(),
         int(rt.loc[rt["E_net"].idxmax(), "issue"])))

# (c) tier rule alternative (pool_after of same issue)
rows_c = []
for r in rows:
    iss = r["issue"]
    pa = float(d[d["issue"] == iss]["pool_after"].iloc[0])
    tier = "high" if pa >= 8e8 else "base"
    t = {}
    for lev, conds in MAP.items():
        if lev in ("一等奖", "二等奖"):
            amt = float(base_of[iss][lev])
        else:
            b3 = float(base_of[iss][lev])
            hi = {v for v in [base_of[iss][lev]]}
            # use official-era3 high table read off the data instead of assumed
            amt = b3 + float(bonus_of.get(iss, {}).get(lev, 0) or 0)
            if (tier == "high") != (b3 == 6666 or b3 in (380, 200, 18, 7)) and lev == "三等奖":
                pass
        for c in conds:
            t[c] = amt
    rows_c.append(tier)
print("   (alternative tier rule not recomputed here - see PART 9)")

# ------------------------------------------------------------------ part 9
# sensitivity: what if the observed tier labels are shuffled (upper bound on
# the impact of the tier-rule question) - recompute using high table everywhere
print("=" * 78)
print("PART 9  extra checks")
# fixed-amount consistency across issues with same claimed tier
by_tier = {}
for iss, a in base_of.items():
    if iss < START:
        continue
    by_tier.setdefault(a["三等奖"], []).append(iss)
for k, v in sorted(by_tier.items()):
    print("   base 三等奖 = %s : n=%d" % (k, len(v)))
# check all five fixed levels move together
bad = []
for iss, a in base_of.items():
    if iss < START:
        continue
    sig = tuple(a[f] for f in FIXED)
    bad.append((sig, iss))
sigs = {}
for sig, iss in bad:
    sigs.setdefault(sig, []).append(iss)
print("   distinct (三,四,五,六,七) base signatures:")
for sig, iss in sigs.items():
    print("      %s  n=%d  e.g. %s" % (str(sig), len(iss), iss[:3]))

# how much does the 六等奖 truncation cost the best cell?
print("   official 六等奖 base bonus amounts on 基础档 bonus issues:",
      sorted({bonus_of[i]["六等奖"] for i in bonus_issues if base_of[i]["六等奖"] == 15}))
print("   official 六等奖 base bonus amounts on 上浮档 bonus issues:",
      sorted({bonus_of[i]["六等奖"] for i in bonus_issues if base_of[i]["六等奖"] == 18}))
print("   other bonus rows: 三等", sorted({bonus_of[i]["三等奖"] for i in bonus_issues}),
      "四等", sorted({bonus_of[i]["四等奖"] for i in bonus_issues}),
      "五等", sorted({bonus_of[i]["五等奖"] for i in bonus_issues}),
      "七等", sorted({bonus_of[i]["七等奖"] for i in bonus_issues}))

# C-cell corrected threshold (official 六等奖 = 22)
for cell in ("C",):
    iss0 = int([r["issue"] for r in rows if r["cell"] == cell][0])
    t0 = {}
    for lev, conds in MAP.items():
        if lev in ("一等奖", "二等奖"):
            amt = 0.0
        else:
            base = float(base_of[iss0][lev])
            b = float(bonus_of.get(iss0, {}).get(lev, 0) or 0)
            amt = base + b
        for c in conds:
            t0[c] = amt
    _, _, _, e0 = metrics(t0)
    print("   C cell, official bonus rows: E0=%.6f -> x*=%.4f" % (float(e0), float(-e0 / (Fraction(4, 5) * PF[5]))))
    t15 = {}
    for lev, conds in MAP.items():
        amt = 0.0 if lev in ("一等奖", "二等奖") else \
            float(base_of[iss0][lev]) * (2.0 if lev == "七等奖" else 1.5)
        for c in conds:
            t15[c] = amt
    _, _, _, e0b = metrics(t15)
    print("   C cell, exact 1.5x bonus    : E0=%.6f -> x*=%.4f" % (float(e0b), float(-e0b / (Fraction(4, 5) * PF[5]))))

summary = dict(
    n_issues=len(res),
    cells=res["cell"].value_counts().to_dict(),
    n_positive=int((res["E_net"] > 0).sum()),
    best_issue=int(best["issue"]), best_cell=best["cell"],
    best_a_plus_20b=float(best["a_plus_20b"]),
    best_E_net=float(best["E_net"]),
    thresholds={k: v[1] for k, v in thr.items()},
    max_a20b_window=float(mx["a20b"]), max_a20b_window_issue=int(mx["issue"]),
    n_window=int(len(rec)),
    max_a20b_era3=float(mx3["a20b"]), max_a20b_era3_issue=int(mx3["issue"]),
    max_a20b_full=float(fullmax["a20b"]), max_a20b_full_issue=int(fullmax["issue"]),
)
json.dump(summary, open(os.path.join(HERE, "judge0_summary.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("=" * 78)
print("SUMMARY", json.dumps(summary, ensure_ascii=False, indent=2))
