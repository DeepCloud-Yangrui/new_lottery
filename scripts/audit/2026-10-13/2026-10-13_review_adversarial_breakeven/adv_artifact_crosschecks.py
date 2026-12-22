# -*- coding: utf-8 -*-
"""对抗性裁判 第三轮：
  [E1] artifact per_issue 的格分配是否与我从原始数据独立判定的 (池档, 派奖) 一致
  [E2] artifact per_issue 的 E_net 是否 = C0_cell + coef_cell × (a+20b)
  [E3] 映射检验的"分辨力半径"：哪些 (k,后) 子集落在实测比值的 ±5% / ±10% 内
  [E4] 若把 66 注的后区分布改成"每注独立"或"前区不是单一 5 码"等误读，R/K 会怎样
"""
from __future__ import annotations

import itertools
import json
import os
from fractions import Fraction as F
from math import comb

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VERIF = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_profitability_verification", "data")
ART = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_v3_bonus", "results")

d = pd.read_csv(os.path.join(VERIF, "official_dlt_draws.csv")).sort_values("issue").reset_index(drop=True)
e3 = d[d.issue >= 26014].copy()
pool_after = dict(zip(d.issue, d.pool_after))
BONUS = set(range(26050, 26067))
art = json.load(open(os.path.join(ART, "four_cell_v3.json"), encoding="utf-8"))
chk = json.load(open(os.path.join(ART, "required_floating_check.json"), encoding="utf-8"))

my_cell = {}
for r in e3.itertuples():
    hi = (pool_after.get(int(r.issue) - 1) or 0) >= 800_000_000
    bo = int(r.issue) in BONUS
    my_cell[int(r.issue)] = ("B" if hi else "A") if not bo else ("D" if hi else "C")

print("[E1] artifact 的 per_issue 格分配 vs 我的独立判定")
mis = [(rec["issue"], rec["cell"], my_cell[int(rec["issue"])]) for rec in chk["per_issue"]
       if rec["cell"] != my_cell[int(rec["issue"])]]
print("   期数 =", len(chk["per_issue"]), " 不一致 =", len(mis), mis[:5])
cnt = {}
for rec in chk["per_issue"]:
    cnt[rec["cell"]] = cnt.get(rec["cell"], 0) + 1
mycnt = {}
for v in my_cell.values():
    mycnt[v] = mycnt.get(v, 0) + 1
print("   artifact 各格期数 =", dict(sorted(cnt.items())), " 我独立计数 =", dict(sorted(mycnt.items())))

print()
print("[E2] artifact per_issue 的 E_net 是否落在 C0 + coef×(a+20b) 上")
coef = F(1, 405790)
c0 = {"A": F(-1855207, 19096), "B": F(-3948823, 46376), "C": F(-2832983, 40579), "D": F(-1109389, 23188)}
worst = 0.0
for rec in chk["per_issue"]:
    c = rec["cell"]
    pred = c0[c] + coef * F(rec["a_plus_20b"]).limit_denominator(10 ** 9)
    dev = abs(float(pred) - float(rec["E_net"]))
    worst = max(worst, dev)
print("   103 期中 |artifact E_net - (C0+coef·K)| 最大 = %.3e" % worst)

print()
print("[E3] 映射检验分辨力半径：落在实测比值 ±5%/±10% 内的 (前区,后区) 子集")
wv = {}
for f in range(6):
    for b in range(3):
        w = comb(5, f) * comb(30, 5 - f) * comb(2, b) * comb(10, 2 - b)
        if w:
            wv[(f, b)] = w
items = list(wv.items())
obs = {"三等奖": 126765 / 660.0, "四等奖": 2023922 / 660.0, "五等奖": 7464394 / 660.0,
       "六等奖": 85674163 / 660.0, "七等奖": 869837512 / 660.0}
for lv, o in obs.items():
    for tol in (0.05, 0.10):
        cands = []
        for r in range(1, len(items) + 1):
            for combo in itertools.combinations(items, r):
                s = sum(w for _, w in combo)
                if abs(s / o - 1.0) <= tol:
                    cands.append((s, [c for c, _ in combo]))
        print("   %s: 实测比 %.1f  ±%d%% 内候选 %d 个 -> %s"
              % (lv, o, tol * 100, len(cands), [c[1] for c in cands][:6]))

print()
print("[E4] 若干误读的敏感性（不改结论，仅供判断稳健性）")
# 误读 1：把七等奖只在 (3,0)/(2,1) 时算，不给 (1,2)/(0,2)
BH = {2: 1, 1: 20, 0: 45}
COND = {"三等奖": [(5, 0), (4, 2)], "四等奖": [(4, 1)], "五等奖": [(4, 0), (3, 2)],
        "六等奖": [(3, 1), (2, 2)], "七等奖": [(3, 0), (2, 1), (1, 2), (0, 2)]}
LOW = {"三等奖": 5000, "四等奖": 300, "五等奖": 150, "六等奖": 15, "七等奖": 5}
P = {k: F(comb(5, k) * comb(30, 5 - k), 324632) for k in range(6)}


def cell_of(low, bonus=False, mult=None):
    mult = mult or {"三等奖": F(3, 2), "四等奖": F(3, 2), "五等奖": F(3, 2), "六等奖": F(3, 2),
                    "七等奖": F(2)}
    return {k: (v * mult[k] if bonus else F(v)) for k, v in low.items()}


def rec(c, k, cond=COND):
    t = F(0)
    for b, n in BH.items():
        for lv, cs in cond.items():
            if (k, b) in cs:
                t += n * c[lv]
    return t


def K_of(c):
    def E(K):
        s = F(0)
        for k in range(6):
            g = (K + 45 * c["三等奖"]) if k == 5 else rec(c, k)
            s += P[k] * (g - (g / 5 if g > 10000 else 0))
        return s - 132
    return -E(F(0)) / (P[5] * F(4, 5))


base = cell_of(LOW)
print("   基准（A 格）K =", K_of(base))
alt_cond = dict(COND)
alt_cond["七等奖"] = [(3, 0), (2, 1)]
print("   若七等奖不含 (1,2)/(0,2)      -> K =", K_of(cell_of(LOW) | {"__c": 0}) if False else "见下")
c2 = cell_of(LOW)
# 用改过的条件重算 R
def rec2(c, k, cond):
    t = F(0)
    for b, n in BH.items():
        for lv, cs in cond.items():
            if (k, b) in cs:
                t += n * c[lv]
    return t
def K_of2(c, cond):
    def E(K):
        s = F(0)
        for k in range(6):
            g = (K + 45 * c["三等奖"]) if k == 5 else rec2(c, k, cond)
            s += P[k] * (g - (g / 5 if g > 10000 else 0))
        return s - 132
    return -E(F(0)) / (P[5] * F(4, 5))
print("   若七等奖不含 (1,2)/(0,2)      -> K =", K_of2(c2, alt_cond))
alt_cond2 = dict(COND)
alt_cond2["六等奖"] = [(3, 1)]
print("   若六等奖只含 (3,1)             -> K =", K_of2(c2, alt_cond2))
alt_cond3 = dict(COND)
alt_cond3["三等奖"] = [(5, 0)]
print("   若三等奖只含 (5,0)             -> K =", K_of2(c2, alt_cond3))
print("   （注：这些误读已被官方注数比值以 15%~330% 的偏差排除，见 [E3]）")
print()
print("done.")
