# -*- coding: utf-8 -*-
"""对抗性裁判 第二轮：逐位核验复核者的旁证数字 + 寻找共享错误前提。

检查项：
  [D1] 复核者 [3] 的系数十进制展开是否真的等于 1/405790（逐位）
  [D2] 复核者 [3] 的 C0 四位数字逐位比对
  [D3] 复核者 [2] 的 R 表 + 课税额
  [D4] 复核者 [8] 的税档向量
  [D5] 复核者末句 "四格阈值/该格历史最大 = 2.43x/1.91x/1.94x/1.37x" 的分母是什么
  [D6] 复核者 "C 格 R(2)/R(3) 由 222.5/1125 变 222/1115，C0 精确减少 63800/324632，
       K_C 精确变为 28329830-63800×1.25 = 28250080" 的符号
  [D7] 奖级映射的"唯一性"（穷举所有子集和为实测权重）
  [D8] artifact 存储的 B 阈值十进制精度
"""
from __future__ import annotations

import itertools
import json
import os
from decimal import Decimal, getcontext
from fractions import Fraction
F = Fraction
from math import comb

import pandas as pd

getcontext().prec = 80
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VERIF = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_profitability_verification", "data")
ART = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_v3_bonus", "results")
OUT = os.path.dirname(os.path.abspath(__file__))

d = pd.read_csv(os.path.join(VERIF, "official_dlt_draws.csv")).sort_values("issue").reset_index(drop=True)
e3 = d[d.issue >= 26014].copy()
pool_after = dict(zip(d.issue, d.pool_after))
PB = {int(i): pool_after.get(int(i) - 1) for i in e3.issue}
BONUS = set(range(26050, 26067))

print("[D1] 1/405790 的高精度展开 vs 复核者引用的数字")
x = Decimal(1) / Decimal(405790)
print("   1/405790 = %s" % x)
rev_coef = "2.46432884004041499297666280588481727001651100322827078045294e-6"
mine = "%.59e" % float(1 / 405790)
print("   float 打印       = %s" % mine)
print("   复核者字符串      = %s" % rev_coef)
print("   与精确值前 60 位一致 =", str(x)[:60] == "0." + rev_coef.replace("e-6", "").replace(".", "")[:58])
print("   → 复核者的尾数数字与 artifact 完全相同，只可能来自 '精确等值' 或 '直接抄 artifact'")
exact_str = ("0." + "0" * 5 + "246432884004041499297666280588481727001651100322827078045294")
print("   手工对齐后的精确串  = %s" % exact_str)
print("   精确串 (前 68 位) == 复核者串  :", str(x).startswith(exact_str))
print("   精确值第 60-80 位续: %s" % str(x)[60:80])

print()
print("[D2] C0 逐位（精确有理数）")
C0exact = {"A": F(-1855207, 19096), "B": F(-3948823, 46376), "C": F(-2832983, 40579)}
C0exact["D"] = F(-1109389, 23188)
rev_c0 = {"A": "-97.15160242982823", "B": "-85.14798602725547", "C": "-69.81401710244215",
          "D": "-47.84323788166293"}
art = json.load(open(os.path.join(ART, "four_cell_v3.json"), encoding="utf-8"))
for c in "ABCD":
    v = Decimal(C0exact[c].numerator) / Decimal(C0exact[c].denominator)
    a = art["cells"][c]["break_even"]["C0_all_non_floating_terms"]
    print("   %s: 精确 %s | 复核者 %s | artifact %s" % (c, str(v)[:26], rev_c0[c], a[:26]))
    print("       精确 - 复核者 = %s ; 精确 - artifact = %s"
          % (v - Decimal(rev_c0[c]), v - Decimal(a)))

print()
print("[D3] 复核者 [2] 的 R/课税表核对（我独立算的四格 R 与课税额）")
LOW = {"三等奖": 5000, "四等奖": 300, "五等奖": 150, "六等奖": 15, "七等奖": 5}
HIGH = {"三等奖": 6666, "四等奖": 380, "五等奖": 200, "六等奖": 18, "七等奖": 7}
MULT = {"三等奖": F(3, 2), "四等奖": F(3, 2), "五等奖": F(3, 2), "六等奖": F(3, 2), "七等奖": F(2)}
COND = {"一等奖": [(5, 2)], "二等奖": [(5, 1)], "三等奖": [(5, 0), (4, 2)], "四等奖": [(4, 1)],
        "五等奖": [(4, 0), (3, 2)], "六等奖": [(3, 1), (2, 2)],
        "七等奖": [(3, 0), (2, 1), (1, 2), (0, 2)]}
BH = {2: 1, 1: 20, 0: 45}


def cell(low, high, bonus):
    amt = dict(low)
    if high:
        amt.update(high)
    out = {"一等奖": None, "二等奖": None}
    for k in ["三等奖", "四等奖", "五等奖", "六等奖", "七等奖"]:
        v = F(amt[k]) * (MULT[k] if bonus else 1)
        out[k] = v
    return out


def rec(amt, k):
    t = F(0)
    for b, n in BH.items():
        for lv, cs in COND.items():
            if (k, b) in cs and amt.get(lv) is not None:
                t += n * amt[lv]
    return t


rev_R = {"A": ["5", "5", "115", "675", "17750"], "B": ["7", "7", "158", "875", "23266"],
         "C": ["10", "10", "222.5", "1125", "26625"], "D": ["14", "14", "307", "1470", "34899"]}
for name, (lo, hi, bo) in {"A": (True, False, False), "B": (False, True, False),
                           "C": (True, False, True), "D": (False, True, True)}.items():
    c = cell(LOW, HIGH, bo) if not hi else cell(LOW, HIGH, bo)
    c = cell(LOW, {}, bo) if not hi else cell(HIGH, {}, bo)
    mine = [str(rec(c, k)) for k in range(5)]
    tax_k4 = 0.2 * float(rec(c, 4))
    print("   %s: R(0..4) 独立 %s | 复核者 %s | 一致 %s ; k=4 课税 = %.4f"
          % (name, mine, rev_R[name], mine == rev_R[name], tax_k4))

print()
print("[D4] 税档向量（独立）")
for name, hi in (("A", False), ("B", True), ("C", False), ("D", True)):
    bo = name in ("C", "D")
    c = cell(LOW, {}, bo) if not hi else cell(HIGH, {}, bo)
    vecs = set()
    for s in range(0, 111):
        K = F(s * 10 ** 6)
        vecs.add(tuple(((K + 45 * c["三等奖"]) if k == 5 else rec(c, k)) > 10000 for k in range(6)))
    print("   %s: 税档向量集合 = %s" % (name, sorted(vecs)))

print()
print("[D5] '四格阈值/该格历史最大' 的分母候选")
rows = []
for r in e3.itertuples():
    pb = PB[r.issue] or 0
    rows.append((int(r.issue), pb >= 800_000_000, int(r.issue) in BONUS,
                 float(r.amt_一等奖) + 20 * float(r.amt_二等奖)))
K = {"A": F(157692595, 4), "B": F(138208805, 4), "C": F(28329830), "D": F(38828615, 2)}
regime = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}
for c in "ABCD":
    hi, bo = regime[c]
    sub = [v for (_, h, b, v) in rows if h == hi and b == bo]
    allv = [v for (_, h, b, v) in rows]
    print("   %s (tier=%s,bonus=%s): 该格 regime 期数=%3d  max=%.0f  ->K/max=%.4f | 用全 era3 max 18,110,000 -> %.4f"
          % (c, "高" if hi else "低", "有" if bo else "无", len(sub),
             max(sub) if sub else -1, float(K[c]) / max(sub) if sub else -1, float(K[c]) / max(allv)))
print("   复核者声称 2.43 / 1.91 / 1.94 / 1.37")
print("   反解复核者的分母：", {c: round(float(K[c]) / x, 0)
                              for c, x in zip("ABCD", (2.43, 1.91, 1.94, 1.37))})
b_all = e3["amt_二等奖"].astype(float)
print("   era3 二等 b 的分位：max=%.0f p95=%.0f" % (b_all.max(), b_all.quantile(0.95)))

print()
print("[D6] 复核者 'K_C 变为 28329830-79750' 的符号检验")
base_C = cell(LOW, {}, True)
alt_C = dict(base_C)
alt_C["六等奖"] = F(15) + F(7)      # 派奖 7 元/注 的替代读法
print("   原 R(2)=%s R(3)=%s ; 替代 R(2)=%s R(3)=%s"
      % (rec(base_C, 2), rec(base_C, 3), rec(alt_C, 2), rec(alt_C, 3)))


def C0(c):
    s = F(0)
    Pk = [F(comb(5, k) * comb(30, 5 - k), 324632) for k in range(6)]
    for k in range(6):
        g = rec(c, k)
        s += Pk[k] * (g - (g / 5 if g > 10000 else 0))
    return s - 132


P5 = F(1, 324632)
dC0 = C0(alt_C) - C0(base_C)
print("   C0 变化 = %s (≈%.9f) ; 期望复核实录的 -63800/324632 = %.9f"
      % (dC0, float(dC0), float(F(-63800, 324632))))
dK = -dC0 / (P5 * F(4, 5))
print("   K 变化 = %s ; 新 K_C = %s (复核者说 28250080)" % (dK, F(28329830) + dK))

print()
print("[D7] 奖级映射唯一性：穷举权重子集和 == 实测官方注数推得的权重")
wv = {}
for f in range(6):
    for b in range(3):
        w = comb(5, f) * comb(30, 5 - f) * comb(2, b) * comb(10, 2 - b)
        if w:
            wv[(f, b)] = w
items = list(wv.items())


def subsets_sum(target, pool):
    hits = []
    for r in range(1, len(pool) + 1):
        for combo in itertools.combinations(pool, r):
            if sum(w for _, w in combo) == target:
                hits.append([cond for cond, _ in combo])
    return hits


for lv, target in (("三等奖", 195), ("四等奖", 3000), ("五等奖", 11100), ("六等奖", 127600),
                   ("七等奖", 1287281)):
    hits = subsets_sum(target, items)
    print("   %s 目标和 %d : 子集解 %d 个 -> %s" % (lv, target, len(hits), hits[:4]))

print()
print("[D8] artifact 存储阈值与精确有理数的差")
chk = json.load(open(os.path.join(ART, "required_floating_check.json"), encoding="utf-8"))
ex = {"A": F(157692595, 4), "B": F(138208805, 4), "C": F(28329830), "D": F(38828615, 2)}
for c in "ABCD":
    v = Decimal(chk["thresholds"][c])
    e = Decimal(ex[c].numerator) / Decimal(ex[c].denominator)
    print("   %s: artifact=%s | 精确=%s | 差=%.3e（相对 %.2e）"
          % (c, chk["thresholds"][c][:30], e, v - e, float((v - e) / e)))
print()
print("done.")
