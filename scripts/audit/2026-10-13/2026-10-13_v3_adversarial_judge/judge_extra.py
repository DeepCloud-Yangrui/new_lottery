# -*- coding: utf-8 -*-
"""补充裁判检查：税口径敏感性、pair_q0.50 分位标签、cell 分布、六等奖口径的官方溯源。"""
import json, sys
from decimal import Decimal as D, getcontext
import pandas as pd
getcontext().prec = 60
sys.stdout.reconfigure(encoding="utf-8")
DATA = "outputs/2026-10-13_5plus12_profitability_verification/data"
dr = pd.read_csv(DATA + "/official_dlt_draws.csv"); dr["issue"] = dr["issue"].astype(int)

# --- 1. 逐注代扣（税口径敏感性） vs 汇总口径 ---
ART = json.load(open("outputs/2026-10-13_5plus12_v3_bonus/results/four_cell_v3.json", encoding="utf-8"))
P5 = D(1) / D(324632)
print("[税口径敏感性] 汇总(整组) vs 逐注代扣 (pair_q0.50):")
for c in "ABCD":
    cl = ART["cells"][c]["cells_by_scenario"]["pair_q0.50"]
    eg = D(cl["expected_gross"]); a = D(cl["first"]); b = D(cl["second"])
    per_note = eg - D("0.2") * P5 * (a + 20 * b) - D(132)
    print("  %s 汇总 E_net=%-22s 逐注 E_net=%-22s 差=+%.6f  均<0=%s" % (
        c, str(D(cl["expected_net_profit"]).quantize(D("1e-6"))), str(per_note.quantize(D("1e-6"))),
        float(per_note - D(cl["expected_net_profit"])), per_note < 0 and D(cl["expected_net_profit"]) < 0))

# --- 2. (a+20b) 经验分位：pair_q0.50 标签是否站得住 ---
s = dr.dropna(subset=["amt_一等奖", "amt_二等奖"]).copy()
s = s[s["amt_一等奖"].notna()]
s["apb"] = s["amt_一等奖"] + 20 * s["amt_二等奖"]
for name, sub in [("全历史 7001-26116", s), ("era2 19019-26013", s[s.issue >= 19019]),
                  ("era3 26014-26116", s[s.issue >= 26014]),
                  ("近500期 (<=26117)", s[s.issue >= 25617])]:
    if len(sub) == 0:
        continue
    print("\n[a+20b 经验分位] %s  n=%d  中位数=%.1f  q05=%.1f q95=%.1f max=%.1f  目标 12685160 的秩=%.3f" % (
        name, len(sub), sub.apb.median(), sub.apb.quantile(0.05), sub.apb.quantile(0.95), sub.apb.max(),
        (sub.apb < 12685160).mean()))
print("  issue 23070 的 a+20b =", float(s[s.issue == 23070].apb.iloc[0]))
print("  p50 边际分位输入 (first=10000000, second=127256) 的 a+20b =", 10000000 + 20 * 127256)
print("  注意 一/二等奖 封顶: 一等奖 max =", s["amt_一等奖"].max(), " 二等奖 max =", s["amt_二等奖"].max())
print("  era3 实测 a+20b: 中位=%.0f max=%.0f" % (s[s.issue >= 26014].apb.median(), s[s.issue >= 26014].apb.max()))
print("  一等奖取到 10,000,000 的期数占比(全历史)=%.3f ; era3=%.3f" % (
    (s["amt_一等奖"] == 10000000).mean(), (s[s.issue >= 26014]["amt_一等奖"] == 10000000).mean()))

# --- 3. 103 期 cell 分布 ---
PI = json.load(open("outputs/2026-10-13_5plus12_v3_bonus/results/required_floating_check.json", encoding="utf-8"))["per_issue"]
from collections import Counter
print("\n[cell 分布 103 期]", Counter(r["cell"] for r in PI))
