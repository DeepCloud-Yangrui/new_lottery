# -*- coding: utf-8 -*-
"""对抗性裁判 第四轮（最后一组）：
  [F1] 用官方逐期单注奖 + 逐期派奖，独立算四格 R(0..4)，与理想四格表比对
  [F2] 替代奖级映射（把 (0,2)/(2,2)/(3,1) 在 六/七等奖 之间互换）对四格 K 的影响
  [F3] 复核者差异说明里 "K_C 变为 28329830-79750" 的复核（已单独确认符号）
  [F4] 若 5+12 是"66 注单张票"以外的形态（例如拆成 11 张 6 注票）→ 派奖资格的影响
"""
from __future__ import annotations

import json
import os
from fractions import Fraction as F
from math import comb

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VERIF = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_profitability_verification", "data")
ART = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_v3_bonus", "results")

d = pd.read_csv(os.path.join(VERIF, "official_dlt_draws.csv")).sort_values("issue").reset_index(drop=True)
lv = pd.read_csv(os.path.join(VERIF, "official_dlt_prize_levels.csv"))
e3 = d[d.issue >= 26014].copy()
pool_after = dict(zip(d.issue, d.pool_after))
BONUS = set(range(26050, 26067))

COND = {"三等奖": [(5, 0), (4, 2)], "四等奖": [(4, 1)], "五等奖": [(4, 0), (3, 2)],
        "六等奖": [(3, 1), (2, 2)], "七等奖": [(3, 0), (2, 1), (1, 2), (0, 2)]}
BH = {2: 1, 1: 20, 0: 45}
LEVELS = ["三等奖", "四等奖", "五等奖", "六等奖", "七等奖"]
IDEAL = {"A": {0: F(5), 1: F(5), 2: F(115), 3: F(675), 4: F(17750)},
         "B": {0: F(7), 1: F(7), 2: F(158), 3: F(875), 4: F(23266)},
         "C": {0: F(10), 1: F(10), 2: F(445, 2), 3: F(1125), 4: F(26625)},
         "D": {0: F(14), 1: F(14), 2: F(307), 3: F(1470), 4: F(34899)}}


def cond_of(k, b, cond=COND):
    for l, cs in cond.items():
        if (k, b) in cs:
            return l
    return None


print("[F1] 官方逐期单注奖（含派奖，取 total/count 口径）→ 四格 R(0..4)")
print("     列：期号 格 R0 R1 R2 R3 R4 （与理想表的最大偏差）")
rec = {}
for r in e3.itertuples():
    iss = int(r.issue)
    hi = (pool_after.get(iss - 1) or 0) >= 800_000_000
    bo = iss in BONUS
    cell = ("B" if hi else "A") if not bo else ("D" if hi else "C")
    eff = {}
    for l in LEVELS:
        base = float(getattr(r, "amt_" + l))
        row = lv[(lv.issue == iss) & (lv.level == l + "派奖")]
        if len(row) and row.iloc[0]["stake_count"]:
            base = base + float(row.iloc[0]["total_amount"]) / float(row.iloc[0]["stake_count"])
        eff[l] = base
    Rs = {}
    for k in range(5):
        tot = 0.0
        for b, n in BH.items():
            l = cond_of(k, b)
            if l:
                tot += n * eff[l]
        Rs[k] = tot
    dev = max(abs(Rs[k] - float(IDEAL[cell][k])) for k in range(5))
    rec[iss] = (cell, dev, Rs)
    if dev > 1e-3:
        print("     !! %d 格 %s 偏差 %.3e  %s" % (iss, cell, dev, {k: round(v, 6) for k, v in Rs.items()}))
worst = max(v[1] for v in rec.values())
print("     逐期最大偏差 = %.3e（>1e-3 的期数 = %d / %d）"
      % (worst, sum(1 for v in rec.values() if v[1] > 1e-3), len(rec)))
for c in "ABCD":
    sub = [v for v in rec.values() if v[0] == c]
    if sub:
        print("     格 %s: %d 期，最大偏差 %.3e，R(2) 取值 %s"
              % (c, len(sub), max(v[1] for v in sub),
                 sorted(set(round(v[2][2], 4) for v in sub))))

print()
print("[F2] 替代映射对四格 K 的影响（把 (0,2)/(2,2)/(3,1) 在 六/七等奖 间互换）")
ALT = {"三等奖": [(5, 0), (4, 2)], "四等奖": [(4, 1)], "五等奖": [(4, 0), (3, 2)],
       "六等奖": [(0, 2)], "七等奖": [(3, 0), (2, 1), (1, 2), (3, 1), (2, 2)]}
LOW = {"三等奖": 5000, "四等奖": 300, "五等奖": 150, "六等奖": 15, "七等奖": 5}
HIGH = {"三等奖": 6666, "四等奖": 380, "五等奖": 200, "六等奖": 18, "七等奖": 7}
MULT = {"三等奖": F(3, 2), "四等奖": F(3, 2), "五等奖": F(3, 2), "六等奖": F(3, 2), "七等奖": F(2)}
P = {k: F(comb(5, k) * comb(30, 5 - k), 324632) for k in range(6)}


def cell_amt(high, bonus, mult=MULT):
    a = dict(HIGH if high else LOW)
    return {k: (F(v) * mult[k] if bonus else F(v)) for k, v in a.items()}


def rec2(c, k, cond):
    t = F(0)
    for b, n in BH.items():
        l = cond_of(k, b, cond)
        if l:
            t += n * c[l]
    return t


def K_of(c, cond):
    def E(K):
        s = F(0)
        for k in range(6):
            g = (K + 45 * c["三等奖"]) if k == 5 else rec2(c, k, cond)
            s += P[k] * (g - (g / 5 if g > 10000 else 0))
        return s - 132
    return -E(F(0)) / (P[5] * F(4, 5))


for name, cond in (("基准映射", COND), ("替代映射 六={(0,2)} 七={(3,0),(2,1),(1,2),(3,1),(2,2)}", ALT)):
    out = {}
    for c, (hi, bo) in (("A", (False, False)), ("B", (True, False)),
                        ("C", (False, True)), ("D", (True, True))):
        out[c] = K_of(cell_amt(hi, bo), cond)
    print("   %-52s %s" % (name, {c: str(out[c]) for c in "ABCD"}))
    if name == "基准映射":
        keep = out
    else:
        print("   相对基准的变化: %s"
              % {c: "%.2f (%.3f%%)" % (float(out[c] - keep[c]), 100 * float((out[c] - keep[c]) / keep[c]))
                 for c in "ABCD"})

print()
print("[F3] 复核者差异说明的符号复核（已在 adv_sidechecks 中确认）")
print("   替代读法 '六等奖派奖 7 元/注' 使 R(2) 222.5→222, R(3) 1125→1115，BOTH 变小")
print("   → C0 变小 → K = -C0/coef 变大：K_C = 28329830 + 79750 = 28409580")
print("   复核者写的是 28329830 - 79750 = 28250080（方向相反）")

print()
print("[F4] 若 5+12 不是单张票（派奖资格不成立）时四格会退化成什么")
print("   派奖资格 = 单张单期 >= 18 元。若被拆成 11 张 6 注票（每张 12 元）→ 全部不合格：")
for c, (hi, bo) in (("A", (False, False)), ("B", (True, False))):
    pass
deg = {"A": K_of(cell_amt(False, False), COND), "B": K_of(cell_amt(True, False), COND),
       "C": K_of(cell_amt(False, False), COND), "D": K_of(cell_amt(True, False), COND)}
print("   C/D 格退化为 A/B 格：阈值回到 %s" % {c: str(deg[c]) for c in "ABCD"})
print("   （对结论的影响：阈值只会更高=更难盈利，不会创造正收益情景）")
print()
print("done.")
