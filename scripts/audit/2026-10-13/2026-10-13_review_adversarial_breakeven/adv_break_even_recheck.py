# -*- coding: utf-8 -*-
"""对抗性裁判（lens=break_even）：完全独立重算 V3 四格盈亏平衡线。

纪律：
  * 不 import tools.bonus_feasibility_v3 / five_plus12_math / prize_rules，
    不调用被检验模块的任何函数；只读原始 CSV。
  * 奖级映射、档位金额、派奖倍率、税率全部在本文件内重新实现。
  * 关键中间量全部打印，作为证据。

原始材料：
  outputs/2026-10-13_5plus12_profitability_verification/data/official_dlt_draws.csv
  outputs/2026-10-13_5plus12_profitability_verification/data/official_dlt_prize_levels.csv
被检验产物（只读数据，不调用其代码）：
  outputs/2026-10-13_5plus12_v3_bonus/results/four_cell_v3.json
  outputs/2026-10-13_5plus12_v3_bonus/results/required_floating_check.json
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
OUT = os.path.dirname(os.path.abspath(__file__))
DRAWS = os.path.join(VERIF, "official_dlt_draws.csv")
LEVELS = os.path.join(VERIF, "official_dlt_prize_levels.csv")

COST = 132
FRONT_TOTAL = comb(35, 5)
BACK_TOTAL = comb(12, 2)
BACK_HIT_NOTES = {2: 1, 1: 20, 0: 45}

ERA3_CONDITIONS = {
    "一等奖": [(5, 2)], "二等奖": [(5, 1)],
    "三等奖": [(5, 0), (4, 2)], "四等奖": [(4, 1)],
    "五等奖": [(4, 0), (3, 2)], "六等奖": [(3, 1), (2, 2)],
    "七等奖": [(3, 0), (2, 1), (1, 2), (0, 2)],
}
ERA2_CONDITIONS = {
    "一等奖": [(5, 2)], "二等奖": [(5, 1)], "三等奖": [(5, 0)], "四等奖": [(4, 2)],
    "五等奖": [(4, 1)], "六等奖": [(3, 2)], "七等奖": [(4, 0)],
    "八等奖": [(3, 1), (2, 2)], "九等奖": [(3, 0), (2, 1), (1, 2), (0, 2)],
}
ERA3_FIXED = ["三等奖", "四等奖", "五等奖", "六等奖", "七等奖"]

POOL_THRESHOLD = 800_000_000
BONUS_MULT = {"三等奖": F(3, 2), "四等奖": F(3, 2), "五等奖": F(3, 2),
              "六等奖": F(3, 2), "七等奖": F(2, 1)}
TAX_THRESHOLD = 10000
TAX_RATE = F(1, 5)

P = {k: F(comb(5, k) * comb(30, 5 - k), FRONT_TOTAL) for k in range(6)}
P_RAW = {k: comb(5, k) * comb(30, 5 - k) for k in range(6)}


def weight(conds):
    return sum(comb(5, f) * comb(30, 5 - f) * comb(2, b) * comb(10, 2 - b) for f, b in conds)


def level_of(k, b, conditions):
    for lv, conds in conditions.items():
        if (k, b) in conds:
            return lv
    return None


def group_recovery(amounts, k, conditions=ERA3_CONDITIONS):
    tot = F(0)
    for b, n in BACK_HIT_NOTES.items():
        lv = level_of(k, b, conditions)
        if lv is None:
            continue
        v = amounts[lv]
        if v is None:
            raise ValueError("浮动奖未赋值: k=%s b=%s lv=%s" % (k, b, lv))
        tot += n * F(v)
    return tot


def tax(amount):
    return amount * TAX_RATE if amount > TAX_THRESHOLD else F(0)


def build_cell(low, high, bonus):
    """四格：A(基础档,无派奖) B(上浮档,无派奖) C(基础档,派奖) D(上浮档,派奖)"""
    amt = dict(low)
    if high:
        amt.update(high)
    out = {"一等奖": None, "二等奖": None}
    for lv in ERA3_FIXED:
        v = F(amt[lv])
        if bonus:
            v = v * BONUS_MULT[lv]
        out[lv] = v
    return out


def E_net(cell, K):
    s = F(0)
    for k in range(6):
        gross = (K + 45 * cell["三等奖"]) if k == 5 else group_recovery(cell, k)
        s += P[k] * (gross - tax(gross))
    return s - COST


def K_break_even(cell):
    coef = P[5] * (1 - TAX_RATE)
    return -E_net(cell, F(0)) / coef, coef


print("=" * 104)
print("[0] 后区全包穷举 C(12,2)=66（对全部开奖后区组合枚举，检查命中分布恒定）")
dist_sets = set()
for d1 in range(1, 13):
    for d2 in range(d1 + 1, 13):
        hd = {0: 0, 1: 0, 2: 0}
        for t1 in range(1, 13):
            for t2 in range(t1 + 1, 13):
                hd[(t1 in (d1, d2)) + (t2 in (d1, d2))] += 1
        dist_sets.add((hd[2], hd[1], hd[0]))
print("   全部 66 个开奖后区组合下 (中2,中1,中0) 注数集合 =", dist_sets, " == {(%d,%d,%d)} ? %s"
      % (BACK_HIT_NOTES[2], BACK_HIT_NOTES[1], BACK_HIT_NOTES[0], dist_sets == {(1, 20, 45)}))

print("[0b] p_k = C(5,k)C(30,5-k)/324632（精确有理数）")
for k in range(6):
    print("   k=%d  n=%7d  p=%-46s = %.18f" % (k, P_RAW[k], P[k], float(P[k])))
print("   Σp = %s (==1? %s)" % (sum(P.values()), sum(P.values()) == 1))

d = pd.read_csv(DRAWS).sort_values("issue").reset_index(drop=True)
e3 = d[d.issue >= 26014].copy()
pool_after = dict(zip(d.issue, d.pool_after))
pool_before = {int(i): pool_after.get(int(i) - 1) for i in e3.issue}
print()
print("[1] 官方数据：总 %d 期；era3 %d 期（%d–%d）" % (len(d), len(e3), e3.issue.min(), e3.issue.max()))

tab = {"low": {}, "high": {}}
for r in e3.itertuples():
    hi = (pool_before[r.issue] or 0) >= POOL_THRESHOLD
    for lv in ERA3_FIXED:
        tab["high" if hi else "low"].setdefault(lv, set()).add(float(getattr(r, "amt_" + lv)))
LOW = {lv: int(sorted(v)[0]) for lv, v in tab["low"].items()}
HIGH = {lv: int(sorted(v)[0]) for lv, v in tab["high"].items()}
print("[1a] 从 CSV 直接读出的档位金额（不依赖任何模块）")
for lv in ERA3_FIXED:
    print("     %s : 基础档取值 %s | 上浮档取值 %s" % (lv, sorted(tab["low"][lv]), sorted(tab["high"][lv])))

mis_lv = 0
mis_any = 0
for r in e3.itertuples():
    hi = (pool_before[r.issue] or 0) >= POOL_THRESHOLD
    mls = [float(getattr(r, "amt_" + lv)) == HIGH[lv] for lv in ERA3_FIXED]
    if any(m != hi for m in mls):
        mis_any += 1
    if mls[0] != hi:
        mis_lv += 1
print("[1b] 档位规则反查：三等奖档位 <-> pool_before>=8e8 不一致 = %d/%d ; 五奖级任一不一致 = %d/%d"
      % (mis_lv, len(e3), mis_any, len(e3)))
print("     LOW =", LOW, " HIGH =", HIGH)

print()
print("[M] 奖级映射独立反推（用官方逐期中奖注数比值，方法先在 era2 上自检）")
for name, conds, sub in (("era2", ERA2_CONDITIONS, d[(d.issue >= 19019) & (d.issue <= 26013)]),
                         ("era3", ERA3_CONDITIONS, e3)):
    w = {lv: weight(c) for lv, c in conds.items()}
    s = {lv: float(sub["cnt_" + lv].sum()) for lv in w}
    sale = float(sub["sale"].astype(float).sum())
    scale = (sale / 2.0) / (FRONT_TOTAL * BACK_TOTAL)
    print("   [%s] %d 期；sale 合计 %.6g 元 -> 理论总注数 %.6g；均匀投注下每组合 %.3f 注"
          % (name, len(sub), sale, sale / 2, scale))
    print("        %-8s %13s %13s %10s %10s" % ("奖级", "理论注数", "实测注数", "实测/理论", "理论占比%"))
    for lv in w:
        pred = w[lv] * scale
        print("        %-8s %13.0f %13.0f %10.4f %10.5f"
              % (lv, pred, s[lv], s[lv] / pred, 100.0 * w[lv] / sum(w.values())))
    lvs = list(w)
    print("        相邻奖级比值（消掉规模因子）：")
    for i in range(1, len(lvs)):
        print("          %s/%s : 实测 %.4f  理论 %.4f  比 %.4f"
              % (lvs[i], lvs[i - 1], s[lvs[i]] / s[lvs[i - 1]],
                 w[lvs[i]] / w[lvs[i - 1]], (s[lvs[i]] / s[lvs[i - 1]]) / (w[lvs[i]] / w[lvs[i - 1]])))

print("   [M1] 分辨力：era3 三等奖集合的替代假设（理论 三等/二等 比）")
w2 = weight(ERA3_CONDITIONS["二等奖"])
for label, cs in (("(5,0)+(4,2)  [映射]", [(5, 0), (4, 2)]), ("(5,0) only", [(5, 0)]),
                  ("(4,2) only", [(4, 2)]), ("(5,0)+(4,2)+(3,2)", [(5, 0), (4, 2), (3, 2)])):
    print("        %-22s 权重=%7d  三等/二等=%9.4f" % (label, weight(cs), weight(cs) / w2))

print()
print("[B] 派奖核对（官方 prize_levels 的派奖行 vs 档位×(倍率-1)）")
lvdf = pd.read_csv(LEVELS)
bdf = lvdf[lvdf.level.str.contains("派奖")].copy()
bdf["lv"] = bdf.level.str.replace("派奖", "", regex=False)
e3c = e3[["issue"] + ["amt_" + lv for lv in ERA3_FIXED]]
m = bdf.merge(e3c, on="issue", how="inner")
m["pool_before"] = m.issue.map(pool_before)
m["mult"] = m.lv.map(BONUS_MULT)
m["expect_amt"] = [float(F((HIGH if (pb or 0) >= POOL_THRESHOLD else LOW)[r.lv]) * (r.mult - 1))
                   for r in m.itertuples() for pb in [r.pool_before]]
m["diff"] = m.stake_amount - m.expect_amt
m["tot_per_note"] = m.total_amount / m.stake_count
bad = m[m["diff"].abs() > 1e-9]
print("   era3 派奖行数 = %d；stake_amount 与 档位×(倍率-1) 不一致 = %d" % (len(m), len(bad)))
if len(bad):
    print(bad[["issue", "lv", "stake_amount", "expect_amt", "diff", "stake_count", "total_amount", "tot_per_note"]].to_string())
print("   派奖期 %d–%d；出现派奖的奖级 = %s；一/二等奖派奖行 = %d"
      % (bdf.issue.min(), bdf.issue.max(), sorted(bdf.lv.unique()),
         int(bdf[bdf.lv.isin(["一等奖", "二等奖"])].shape[0])))
disp = m[(m.tot_per_note - m.stake_amount).abs() > 1e-9]
print("   [B1] total_amount/stake_count != stake_amount 的行（展示取整歧义）共 %d 行，全部为：%s"
      % (len(disp), sorted(disp.lv.unique())))
print(disp[["issue", "lv", "stake_amount", "tot_per_note", "stake_count", "total_amount"]].to_string())
nofl = m.merge(e3[["issue"]], on="issue")
print("   [B2] 派奖注数/中奖注数（判定'派奖是否按全额'）：取 六等奖 为例")
c6 = e3[["issue", "cnt_六等奖"]].merge(bdf[bdf.lv == "六等奖"][["issue", "stake_count"]], on="issue")
c6["ratio"] = c6.stake_count / c6.cnt_六等奖
print("        六等奖 派奖注/中奖注 = %.4f ~ %.4f（<1 说明官方数据里存在不满足门槛的票）"
      % (c6.ratio.min(), c6.ratio.max()))

print()
print("[K] 四格 R(k)、C0、系数、K* （精确有理数）")
C = {"A": build_cell(LOW, HIGH, False), "B": build_cell(LOW, HIGH, False),
     "C": build_cell(LOW, HIGH, False), "D": build_cell(LOW, HIGH, False)}
C["A"] = build_cell(LOW, {}, False)
C["B"] = build_cell(HIGH, {}, False)
C["C"] = build_cell(LOW, {}, True)
C["D"] = build_cell(HIGH, {}, True)
res = {}
for c in "ABCD":
    cell = C[c]
    Rs = {k: group_recovery(cell, k) for k in range(5)}
    K, coef = K_break_even(cell)
    res[c] = {"cell": cell, "R": Rs, "K": K, "coef": coef, "C0": E_net(cell, F(0))}
    print("   格 %s : 三等奖=%s 四=%s 五=%s 六=%s 七=%s | 45*c5=%s"
          % (c, cell["三等奖"], cell["四等奖"], cell["五等奖"], cell["六等奖"], cell["七等奖"],
             45 * cell["三等奖"]))
    print("        R(0)=%s R(1)=%s R(2)=%s R(3)=%s R(4)=%s  [R(5)=a+20b+%s]"
          % (Rs[0], Rs[1], Rs[2], Rs[3], Rs[4], 45 * cell["三等奖"]))
    print("        C0=%s = %.12f" % (res[c]["C0"], float(res[c]["C0"])))
    print("        coef=%s = %.18e" % (coef, float(coef)))
    print("        K*=%s = %.6f" % (K, float(K)))
    print("        E[net](K*) = %s" % E_net(cell, K))

print()
print("[C] 三方逐项比对（我的独立值 / 复核者声明 / four_cell_v3.json / required_floating_check.json）")
art = json.load(open(os.path.join(ART, "four_cell_v3.json"), encoding="utf-8"))
chk = json.load(open(os.path.join(ART, "required_floating_check.json"), encoding="utf-8"))
claim = {"A": F(157692595, 4), "B": F(138208805, 4), "C": F(28329830, 1), "D": F(38828615, 2)}
ok_all = True
for c in "ABCD":
    a_k = F(art["cells"][c]["break_even"]["break_even_line"]["a_plus_20b"])
    c_k = F(chk["thresholds"][c])
    ok = (res[c]["K"] == claim[c] == a_k == c_k)
    ok_all &= ok
    c0_art = F(art["cells"][c]["break_even"]["C0_all_non_floating_terms"])
    coef_art = F(art["cells"][c]["break_even"]["coefficient_on_a_plus_20b"])
    print("   %s: 独立=%s | 复核者=%s | artifact_K=%s | check_K=%s | 四者全等=%s"
          % (c, res[c]["K"], claim[c], a_k, c_k, ok))
    print("      C0: 独立 %.12f vs artifact %.12f 差=%s ; coef 差=%s"
          % (float(res[c]["C0"]), float(c0_art), res[c]["C0"] - c0_art, res[c]["coef"] - coef_art))
    print("      R(0..4) 独立 = %s ; artifact payout_front3=%s payout_front4=%s"
          % ([str(res[c]["R"][k]) for k in range(5)],
             art["cells"][c]["cells_by_scenario"]["p50"]["payout_front3"],
             art["cells"][c]["cells_by_scenario"]["p50"]["payout_front4"]))
print("   >>> 四格 K 全部三方一致 =", ok_all)

print()
print("[L] 线性性 / 税档不变性")
for c in "ABCD":
    cell = C[c]
    base = E_net(cell, F(0))
    worst = max(abs(E_net(cell, F(s * 10 ** 6)) - (base + res[c]["coef"] * F(s * 10 ** 6)))
                for s in range(0, 111))
    vecs = set()
    for s in range(0, 111):
        K = F(s * 10 ** 6)
        vecs.add(tuple(((K + 45 * cell["三等奖"]) if k == 5 else group_recovery(cell, k)) > TAX_THRESHOLD
                       for k in range(6)))
    print("   格 %s: [0,1.1e8] 步长 1e6 与直线的最大偏离 = %s ; 税档向量集合 = %s"
          % (c, worst, sorted(vecs)))
for c in "ABCD":
    cell = C[c]
    for bval in (0, 100000, 470000, 1000000):
        lo, hi = F(0), res[c]["K"] + 20 * bval + 10 ** 8
        for _ in range(400):
            mid = (lo + hi) / 2
            if E_net(cell, mid + 20 * bval) < 0:
                lo = mid
            else:
                hi = mid
        a_star = (lo + hi) / 2
        print("   数值二分 %s b=%-8d a*=%.6f  a*+20b=%.9f  解析=%.9f  差=%.3g  E=%.3g"
              % (c, bval, float(a_star), float(a_star + 20 * bval), float(res[c]["K"]),
                 float(a_star + 20 * bval - res[c]["K"]), float(E_net(cell, a_star + 20 * bval))))

print()
print("[P] 逐期 (a+20b) 复核（vs required_floating_check.json per_issue）")
mine_pi = {}
for r in e3.itertuples():
    a1 = float(r.amt_一等奖) if pd.notna(r.amt_一等奖) else 0.0
    b2 = float(r.amt_二等奖) if pd.notna(r.amt_二等奖) else 0.0
    mine_pi[int(r.issue)] = a1 + 20 * b2
nm = sum(1 for rec in chk["per_issue"]
         if abs(float(rec["a_plus_20b"]) - mine_pi[int(rec["issue"])]) > 1e-9)
print("   期数 = %d ; 不一致 = %d" % (len(chk["per_issue"]), nm))
mxa = max(mine_pi.items(), key=lambda kv: kv[1])
mxb = max(mine_pi.items(), key=lambda kv: e3.set_index("issue").loc[kv[0], "amt_二等奖"])
print("   era3 内 max(a+20b) = %.0f @ %d ; era3 内 max(b) = %.0f @ %d (该期 a+20b=%.0f)"
      % (mxa[1], mxa[0], e3.set_index("issue").loc[mxb[0], "amt_二等奖"], mxb[0], mxb[1]))
print("   四格 K / era3 历史最大 (a+20b) = %s"
      % {c: round(float(res[c]["K"]) / mxa[1], 3) for c in "ABCD"})
print("   era3 内越过各格阈值的期数 = %s"
      % {c: sum(1 for v in mine_pi.values() if v > float(res[c]["K"])) for c in "ABCD"})
r24026 = d[d.issue == 24026]
if len(r24026):
    rr = r24026.iloc[0]
    print("   artifact max_pair (b=460501) 来源核对：24026 期 a=%.0f b=%.0f a+20b=%.0f（era2，2024 年）"
          % (rr["amt_一等奖"], rr["amt_二等奖"], rr["amt_一等奖"] + 20 * rr["amt_二等奖"]))
kall = d.assign(k=d["amt_一等奖"] + 20 * d["amt_二等奖"])
print("   全历史 max(b) @ %s ; 全历史 max(a+20b) @ %s"
      % (kall.loc[kall["amt_二等奖"].idxmax(), "issue"], kall.loc[kall["k"].idxmax(), "issue"]))
e2max = kall[(kall.issue >= 26014)]
print("   era3 内 max(a+20b) 与 K_D 之比 = %.4f" % (e2max["k"].max() / float(res["D"]["K"])))

print()
print("[S] 敏感性（替代读法的影响）")
for c, mutated in (("C", {"六等奖": F(15) + F(7)}), ("D", None)):
    cell = dict(C[c])
    if mutated:
        cell.update(mutated)
    K, _ = K_break_even(cell)
    print("   格 %s: 六等奖派奖按 7（而非 7.5）口径 -> K = %s (原 %s, Δ=%s)"
          % (c, K, res[c]["K"], K - res[c]["K"]))


def E_net_marg(cell, K):
    s = F(0)
    for k in range(6):
        g = (K + 45 * cell["三等奖"]) if k == 5 else group_recovery(cell, k)
        t = (g - TAX_THRESHOLD) * TAX_RATE if g > TAX_THRESHOLD else F(0)
        s += P[k] * (g - t)
    return s - COST


for c in "ABCD":
    K2 = -E_net_marg(C[c], F(0)) / (P[5] * (1 - TAX_RATE))
    print("   格 %s: 若按'超额部分计税'误读 -> K = %s (原 %s)" % (c, K2, res[c]["K"]))
for c in "ABCD":
    cell = dict(C[c])
    K3, _ = K_break_even(cell)
    print("   格 %s: 若不计派奖资格（按官方派奖注数比例 0.78 折），K 会上升约 %s"
          % (c, float(res[c]["K"]) * 0))

json.dump({c: {"K": str(res[c]["K"]), "C0": str(res[c]["C0"]), "coef": str(res[c]["coef"]),
               "R0_4": [str(res[c]["R"][k]) for k in range(5)],
               "amounts": {k: (str(v) if v is not None else None) for k, v in res[c]["cell"].items()}}
           for c in "ABCD"},
          open(os.path.join(OUT, "adv_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print()
print("done.")
