# -*- coding: utf-8 -*-
"""对抗性裁判：从原始规则/官方数据独立重算四格，不 import 被检验模块、不 import 复核者脚本。"""
from fractions import Fraction as F
from itertools import combinations
import json, sys
sys.stdout.reconfigure(encoding="utf-8")

# ---- 1. 手工转录 2026 era3 规则（来自 prize_rules.py 的公开内容 + 官方逐期数据交叉验证）----
# 奖级 -> (前区命中, 后区命中) 集合
COND = {
    "一": {(5, 2)}, "二": {(5, 1)},
    "三": {(5, 0), (4, 2)}, "四": {(4, 1)},
    "五": {(4, 0), (3, 2)}, "六": {(3, 1), (2, 2)},
    "七": {(3, 0), (2, 1), (1, 2), (0, 2)},
}
BASE = {"三": 5000, "四": 300, "五": 150, "六": 15, "七": 5}
HIGH = {"三": 6666, "四": 380, "五": 200, "六": 18, "七": 7}
# 2026 派奖：三~六 +50%，七 +100%
BONUS = {"三": F(1, 2), "四": F(1, 2), "五": F(1, 2), "六": F(1, 2), "七": F(1, 1)}
COST = 132

def rk(front_hit, per_note):
    """后区全包命中分布 {2:1, 1:20, 0:45}（C(12,2)=66）"""
    return sum(n * per_note.get((front_hit, bh), F(0)) for bh, n in {2: 1, 1: 20, 0: 45}.items())

def build(tier, bonus_on):
    base = BASE if tier == "基础" else HIGH
    pn = {}
    for lv, cs in COND.items():
        if lv in ("一", "二"):
            continue
        v = F(base[lv])
        if bonus_on:
            v = v * (1 + BONUS[lv])
        for c in cs:
            pn[c] = v
    return pn

# ---- 2. 概率（后区全包之外，前区命中 K~超几何）----
C35 = len(list(combinations(range(35), 5)))
P = [F(0)] * 6
for k in range(6):
    P[k] = F(len(list(combinations(range(5), k))) * len(list(combinations(range(30), 5 - k))), C35)
print("C(35,5) =", C35)
print("sum P   =", float(sum(P)))
print("P =", [str(p) for p in P])

def cell(tier, bonus_on, a, b):
    pn = build(tier, bonus_on)
    v3 = F(BASE["三"] if tier == "基础" else HIGH["三"])
    if bonus_on:
        v3 = v3 * (1 + BONUS["三"])
    pn[(5, 0)] = v3
    pn[(5, 1)] = F(b)
    pn[(5, 2)] = F(a)
    if bonus_on:  # 一等奖不派奖（公告只派三~七），二等奖同
        pass
    R = {k: rk(k, pn) for k in range(6)}
    eg = sum(P[k] * R[k] for k in range(6))
    etax = sum((F(1, 5) * P[k] * R[k]) for k in range(6) if R[k] > 10000)
    enet = eg - COST - etax
    return dict(R=R, eg=eg, etax=etax, enet=enet, roi=enet / COST), pn

# ---- 3. 浮动输入：pair_q0.50 ----
A0, B0 = 10000000, 134258
print("\nA+20B =", A0 + 20 * B0)

# 复核者声称值 & 产物声称值
CLAIM = {  # (R3, R4, E_gross, E_net, ROI)
 "A": (675, 17750, "75.7028419872348", "-65.8911968013012", "-0.499175733"),
 "B": (875, 23266, "88.2623924936544", "-53.8875803987284", "-0.408239245"),
 "C": (1125, 26625, "103.929896005323", "-38.5536114739151", "-0.292072814"),
 "D": (1470, 34899, "126.734576381872", "-16.5828322531359", "-0.125627517"),
}
ART = json.load(open("outputs/2026-10-13_5plus12_v3_bonus/results/four_cell_v3.json", encoding="utf-8"))
print("\ncell tier bonus   R3     R4   E_gross(%.13f) E_tax(%.13f) E_net(%.13f)  ROI%%   | claim match E_net/ROI | art match")
out = {}
for name, tier, bonus_on in [("A", "基础", False), ("B", "上浮", False), ("C", "基础", True), ("D", "上浮", True)]:
    rec, pn = cell(tier, bonus_on, A0, B0)
    out[name] = rec
    cl = CLAIM[name]
    ok_res = (float(rec["R"][3]) == cl[0] and float(rec["R"][4]) == cl[1])
    ok_net = abs(float(rec["enet"]) - float(cl[3])) < 1e-9
    ok_roi = abs(float(rec["roi"]) - float(cl[4])) < 1e-9
    art = ART["cells"][name]["cells_by_scenario"]["pair_q0.50"]
    ok_art = (abs(float(rec["enet"]) - float(art["expected_net_profit"])) < 1e-9 and
              abs(float(rec["eg"]) - float(art["expected_gross"])) < 1e-12)
    print("%s %s %s %6d %6d %20.13f %13.9f %18.13f %9.4f | R%s E[net]%s ROI%s | art%s" % (
        name, tier, "开" if bonus_on else "关", float(rec["R"][3]), float(rec["R"][4]),
        float(rec["eg"]), float(rec["etax"]), float(rec["enet"]), float(rec["roi"]) * 100,
        ok_res, ok_net, ok_roi, ok_art))

print("\n逐 outcome gross（我的 R(k) vs 产物 outcomes.gross）:")
for name in "ABCD":
    art = ART["cells"][name]["cells_by_scenario"]["pair_q0.50"]
    mine = [float(out[name]["R"][k]) for k in range(6)]
    theirs = [float(o["gross"]) for o in art["outcomes"]]
    print(" ", name, "mine", mine, "match", all(abs(x - y) < 1e-9 for x, y in zip(mine, theirs)))

# ---- 4. 盈亏平衡：E[net]=0 时的 (a+20b) ----
print("\n盈亏平衡阈值 (a+20b):")
th = {}
for name in "ABCD":
    rec = out[name]
    p5 = P[5]
    # E[net] = c0 + 0.8*P5*(a+20b);  0.8 = 1 - 税
    c0 = rec["enet"] - F(4, 5) * p5 * (A0 + 20 * B0)
    t = -c0 / (F(4, 5) * p5)
    th[name] = t
    print(" ", name, float(t), " artifact:", ART["cells"][name]["break_even"].get("required_a_plus_20b", "?"))
print("\n产物 thresholds:", json.load(open("outputs/2026-10-13_5plus12_v3_bonus/results/required_floating_check.json", encoding="utf-8"))["thresholds"])
json.dump({k: {"R3": str(v["R"][3]), "R4": str(v["R"][4]), "E_gross": str(v["eg"]),
               "E_tax": str(v["etax"]), "E_net": str(v["enet"]), "ROI": str(v["roi"]),
               "threshold_a_plus_20b": str(th[k])} for k, v in out.items()},
          open("outputs/2026-10-13_v3_adversarial_judge/results/judge_four_cell.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
