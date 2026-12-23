# -*- coding: utf-8 -*-
"""独立复核（镜头1）：V3 four_cell 的 R(3)/R(4) 与每期期望净收益。

纪律
----
* 不 import tools/bonus_feasibility_v3、不 import tools/run_bonus_feasibility_v3。
* era3 规则常量由 prize_rules.py 源码**手工转录**到本文件（见 ERA3_LEVELS /
  BASIC / HIGH / POOL_THRESHOLD），随后仅做一次"转录是否正确"的常量比对；
  所有金额、概率、期望、课税均由本文件的公式独立推导。
* 概率用 math.comb 直接算超几何。
* 固定奖档位/派奖窗口用**官方逐期数据**独立校验（不依赖被检验实现的假设）。
* 金额用 Decimal(60 位) 精确算，避免浮点误差掩盖不一致。

输出：控制台 + results/recheck_lens1.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from decimal import Decimal, getcontext

getcontext().prec = 60

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

V3_JSON = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_v3_bonus",
                       "results", "four_cell_v3.json")
V3_CHECK = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_v3_bonus",
                        "results", "required_floating_check.json")
DRAWS = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_profitability_verification",
                     "data", "official_dlt_draws.csv")
LEVELS = os.path.join(ROOT, "outputs", "2026-10-13_5plus12_profitability_verification",
                      "data", "official_dlt_prize_levels.csv")

D = Decimal
def dec(x):
    return D(str(x))

OUT = {}


def log(*a):
    print(*a)
    OUT.setdefault("_log", []).append(" ".join(str(x) for x in a))


# ===========================================================================
# 0. era3 规则常量（手工转录自 prize_rules.py:81-103）
# ===========================================================================
ERA3_LEVELS = {
    "一等奖": [(5, 2)],
    "二等奖": [(5, 1)],
    "三等奖": [(5, 0), (4, 2)],
    "四等奖": [(4, 1)],
    "五等奖": [(4, 0), (3, 2)],
    "六等奖": [(3, 1), (2, 2)],
    "七等奖": [(3, 0), (2, 1), (1, 2), (0, 2)],
}
BASIC = {"三等奖": 5000, "四等奖": 300, "五等奖": 150, "六等奖": 15, "七等奖": 5}
HIGH = {"三等奖": 6666, "四等奖": 380, "五等奖": 200, "六等奖": 18, "七等奖": 7}
POOL_THRESHOLD = 800_000_000          # 当期开奖前奖池 >= 8 亿 -> 上浮档
BACK_HIT_TICKETS = {2: 1, 1: 20, 0: 45}   # 后区全包 12 选 2 = 66 注
COST = D(132)                          # 66 注 x 2 元
TAX_THRESHOLD = D(10000)
TAX_RATE = D("0.2")
BONUS_50 = ("三等奖", "四等奖", "五等奖", "六等奖")   # +50%
BONUS_100 = ("七等奖",)                                # +100%
BONUS_WINDOW = (26050, 26066)          # 官方公告：26050 起；结束公告：26066 期派完

# --- 仅做"转录是否正确"的常量比对（不使用其任何函数/表） ---
try:
    sys.path.insert(0, ROOT)
    import prize_rules as PR  # noqa
    lv_ok = {k: sorted(v) for k, v in PR.LEVEL_CONDITIONS["era3"].items()} == \
            {k: sorted(v) for k, v in ERA3_LEVELS.items()}
    log("[转录比对] LEVEL_CONDITIONS['era3'] 与我手工转录一致:",
        lv_ok and {k: PR.BASIC_AMOUNT["era3"][k] for k in BASIC} == BASIC
        and PR.ERA3_HIGH_AMOUNT == HIGH
        and PR.ERA3_POOL_THRESHOLD == POOL_THRESHOLD
        and PR.BACK_HIT_TICKETS == BACK_HIT_TICKETS
        and PR.COST_PER_GROUP == int(COST))
    OUT["transcription_matches_prize_rules"] = bool(
        lv_ok and {k: PR.BASIC_AMOUNT["era3"][k] for k in BASIC} == BASIC
        and PR.ERA3_HIGH_AMOUNT == HIGH)
    # era3 一/二等奖是否有固定档（有 None 说明是浮动奖）
    OUT["era3_first_second_are_floating"] = (
        PR.BASIC_AMOUNT["era3"].get("一等奖") is None
        and PR.BASIC_AMOUNT["era3"].get("二等奖") is None)
except Exception as e:  # pragma: no cover
    log("[转录比对] 跳过 prize_rules 比对:", e)


# ===========================================================================
# 1. 概率：超几何 P(K=k)=C(5,k)C(30,5-k)/C(35,5)
# ===========================================================================
N_FRONT, DRAW_FRONT = 35, 5
PROB = {k: D(math.comb(DRAW_FRONT, k)) * D(math.comb(N_FRONT - DRAW_FRONT, DRAW_FRONT - k))
        / D(math.comb(N_FRONT, DRAW_FRONT)) for k in range(6)}
log("C(35,5) =", math.comb(35, 5))
log("P(K=k) k=0..5:", [str(p.quantize(D("1e-12"))) for p in PROB.values()])
log("sum P =", str(sum(PROB.values())))
OUT["comb_35_5"] = math.comb(35, 5)
OUT["prob_k"] = {k: str(PROB[k]) for k in PROB}
OUT["prob_sum"] = str(sum(PROB.values()))


# ===========================================================================
# 2. R(k)：一组 5+12 的前区命中 k 时的总奖金
# ===========================================================================
def bonus_amount(level, amount, mode):
    """派奖后的单注金额。mode: 'exact'（规则文本 50%）/'official_floor'（官方公布值）。

    官方逐期数据显示：三/四/五等奖派奖恰为 50%，七等奖派奖恰为 100%；
    唯一非整数处是基础档六等奖 15 x 50% = 7.5，官方公布 7 元（地板）。
    """
    if mode == "none":
        return amount
    if level in BONUS_50:
        if mode == "exact":
            return amount * D("1.5")
        return amount + (amount * D("0.5")).to_integral_value(rounding="ROUND_FLOOR")
    if level in BONUS_100:
        return amount * 2
    return amount


def per_note_table(tier, bonus_mode):
    """{(前区命中, 后区命中): 单注固定奖金额}（不含浮动的一、二等奖）"""
    amounts = HIGH if tier == "high" else BASIC
    t = {}
    for lvl, conds in ERA3_LEVELS.items():
        if lvl in ("一等奖", "二等奖"):
            continue
        for c in conds:
            t[c] = bonus_amount(lvl, D(amounts[lvl]), bonus_mode)
    return t


def R_table(tier, bonus_mode, a, b):
    """R[k] = 前区命中 k 时整组  66 注的税前总奖金。a/b 为一、二等奖单注奖金。"""
    t = per_note_table(tier, bonus_mode)
    R = {}
    for k in range(6):
        s = sum(D(n) * t.get((k, bh), D(0)) for bh, n in BACK_HIT_TICKETS.items())
        if k == 5:
            s += a + D(20) * b          # (5,2)->一等 a ；(5,1)->二等 b x20 注
        R[k] = s
    return R, t


def expect(R, tax=True):
    """返回 (E[税前], E[税], E[税后], E[净收益], ROI)"""
    e_gross = D(0)
    e_tax = D(0)
    for k in range(6):
        g = R[k]
        tx = (g * TAX_RATE) if (tax and g > TAX_THRESHOLD) else D(0)
        e_gross += PROB[k] * g
        e_tax += PROB[k] * tx
    e_net_after_tax = e_gross - e_tax
    return e_gross, e_tax, e_net_after_tax, e_net_after_tax - COST, (e_net_after_tax - COST) / COST


# ===========================================================================
# 3. 浮动奖输入：从被检验产物读 pair_q0.50 的 first/second
# ===========================================================================
v3 = json.load(open(V3_JSON, encoding="utf-8"))
pair = v3["floating_inputs"]["pair_q0.50"]
FIRST = dec(pair["first"])
SECOND = dec(pair["second"])
log("\n[pair_q0.50] first =", pair["first"], " second =", pair["second"],
    " source =", pair["source"], " source_issue =", pair["source_issue"])
OUT["pair_q0.50"] = dict(pair)

CELLS = {
    "A": dict(tier="base", bonus="none"),
    "B": dict(tier="high", bonus="none"),
    "C": dict(tier="base", bonus="exact"),
    "D": dict(tier="high", bonus="exact"),
}

log("\n================ 独立重算：4 x 7 ================")
header = ("cell", "tier", "bonus", "R3", "R4", "E_gross", "E_tax", "E_net", "ROI")
log("%-5s %-6s %-6s %10s %10s %12s %12s %12s %9s" % header)
mine = {}
for cell, cfg in CELLS.items():
    t = "高" if cfg["tier"] == "high" else "基"
    b = "开" if cfg["bonus"] != "none" else "关"
    R, _ = R_table(cfg["tier"], cfg["bonus"], FIRST, SECOND)
    eg, et, enet, e_net, roi = expect(R)
    mine[cell] = dict(tier=t, bonus=b, R3=R[3], R4=R[4], R=R,
                      E_gross=eg, E_tax=et, E_net_after_tax=enet, E_net=e_net, ROI=roi)
    log("%-5s %-6s %-6s %10s %10s %12s %12s %12s %9s" % (
        cell, t, b, str(R[3]), str(R[4]),
        str(eg.quantize(D("1e-4"))), str(et.quantize(D("1e-4"))),
        str(e_net.quantize(D("1e-4"))), "%.4f%%" % (float(roi) * 100)))

log("\n逐档明细（R[k]、税额、税后）:")
for cell, cfg in CELLS.items():
    R, t = R_table(cfg["tier"], cfg["bonus"], FIRST, SECOND)
    log("--- cell", cell, "(", ("上浮" if cfg["tier"] == "high" else "基础"), "/派奖",
        ("开" if cfg["bonus"] != "none" else "关"), ") 单注固定奖表:",
        {str(k): str(v) for k, v in sorted(t.items())})
    for k in range(6):
        g = R[k]
        taxed = g > TAX_THRESHOLD
        tx = g * TAX_RATE if taxed else D(0)
        log("    k=%d  P=%-22s gross=%-14s taxed=%-5s tax=%-12s after=%s" % (
            k, str(PROB[k].quantize(D("1e-10"))), str(g), taxed,
            str(tx.quantize(D("1e-6"))), str((g - tx))))

# 官方公布值（地板）口径的 C 格
Rc_floor, _ = R_table("base", "official_floor", FIRST, SECOND)
egf, etf, enf, enetf, roif = expect(Rc_floor)
OUT["C_official_floor_variant"] = dict(
    R3=str(Rc_floor[3]), R2=str(Rc_floor[2]), R4=str(Rc_floor[4]),
    E_gross=str(egf), E_tax=str(etf), E_net=str(enetf), ROI=str(roif))
log("\n[口径B] C 格若按官方公布的单注派奖额（六等奖派奖=7元，即 15->22）:"
    " R3=%s R2=%s E[税前]=%s E[净收益]=%s ROI=%.4f%%" % (
        Rc_floor[3], Rc_floor[2], egf.quantize(D("1e-6")),
        enetf.quantize(D("1e-4")), float(roif) * 100))

# ===========================================================================
# 4. 与被检验结论对比
# ===========================================================================
log("\n================ 对比 four_cell_v3.json cells_by_scenario.pair_q0.50 ================")
cmp_rows = []
for cell in "ABCD":
    cl = v3["cells"][cell]["cells_by_scenario"]["pair_q0.50"]
    m = mine[cell]
    for key, claimed_s, mine_s, tol in [
        ("R3", cl["payout_front3"], m["R3"], D("1e-9")),
        ("R4", cl["payout_front4"], m["R4"], D("1e-9")),
        ("E_gross", cl["expected_gross"], m["E_gross"], D("1e-9")),
        ("E_net", cl["expected_net_profit"], m["E_net"], D("1e-9")),
        ("ROI", cl["expected_roi"], m["ROI"], D("1e-9")),
    ]:
        dm = dec(claimed_s)
        diff = dm - mine_s
        ok = abs(diff) <= tol
        cmp_rows.append(dict(cell=cell, key=key, claimed=claimed_s,
                             mine=str(mine_s), diff=str(diff), match=bool(ok)))
        log("cell %s %-8s claimed=%-34s mine=%-34s diff=%s %s" % (
            cell, key, str(dm.quantize(D('1e-9'))), str(mine_s.quantize(D('1e-9'))),
            str(diff.quantize(D('1e-12'))), "OK" if ok else "**MISMATCH**"))
OUT["comparison"] = cmp_rows
OUT["all_match_pair_q0.50"] = all(r["match"] for r in cmp_rows)

# 逐 outcome gross 对比
log("\n逐 outcome gross 对比（cell, k, claimed, mine）:")
oc_rows = []
for cell in "ABCD":
    cl = v3["cells"][cell]["cells_by_scenario"]["pair_q0.50"]
    m = mine[cell]
    for o in cl["outcomes"]:
        k = o["k"]
        d = dec(o["gross"]) - m["R"][k]
        oc_rows.append(dict(cell=cell, k=k, claimed=o["gross"],
                            mine=str(m["R"][k]), diff=str(d)))
        if d != 0:
            log("  MISMATCH cell %s k=%d claimed=%s mine=%s" % (cell, k, o["gross"], m["R"][k]))
OUT["outcome_gross_compare"] = oc_rows
OUT["all_outcome_gross_match"] = all(dec(r["diff"]) == 0 for r in oc_rows)
log("  全部 outcome gross 一致:", OUT["all_outcome_gross_match"])

# ===========================================================================
# 5. 官方逐期数据独立校验：档位阈值 + 派奖窗口 + 抽检固定奖
# ===========================================================================
import pandas as pd  # noqa: E402

dr = pd.read_csv(DRAWS)
dr = dr[dr.issue >= 26014].sort_values("issue").reset_index(drop=True)
lv = pd.read_csv(LEVELS)
lv = lv[lv.issue >= 26014]
lvp = lv.pivot_table(index="issue", columns="level", values="stake_amount", aggfunc="first")

BASE_PAT = (5000, 300, 150, 15, 5)
HIGH_PAT = (6666, 380, 200, 18, 7)
FIXED = ["三等奖", "四等奖", "五等奖", "六等奖", "七等奖"]

pool_after = dict(zip(dr.issue, dr.pool_after))
bad_tier = []
for i, row in dr.iterrows():
    iss = int(row.issue)
    prev = int(dr.issue.iloc[i - 1]) if i > 0 else None
    before = pool_after.get(prev)
    pred = "high" if (before is not None and before >= POOL_THRESHOLD) else "base"
    obs = tuple(row["amt_" + f] for f in FIXED)
    obs_tier = "base" if obs == BASE_PAT else ("high" if obs == HIGH_PAT else "OTHER:%s" % (obs,))
    if obs_tier != pred:
        bad_tier.append((iss, pred, obs_tier, before))

log("\n[官方数据校验] era3 期数 =", len(dr), " 档位规则(pool_before>=8亿->上浮)不符 =",
    len(bad_tier), bad_tier[:5])
OUT["era3_issues"] = int(len(dr))
OUT["tier_rule_mismatches"] = bad_tier

# 派奖窗口：官方逐期表里存在派奖行的期号
has_bonus = sorted(int(x) for x in lvp.index if pd.notna(lvp.loc[x].get("六等奖派奖")))
log("[官方数据校验] 存在派奖行的期号:", has_bonus[0], "-", has_bonus[-1], "共", len(has_bonus),
    "期；窗口连续 =", has_bonus == list(range(has_bonus[0], has_bonus[-1] + 1)))
OUT["official_bonus_issues"] = [has_bonus[0], has_bonus[-1], len(has_bonus)]
OUT["bonus_window_matches_rule"] = (has_bonus[0], has_bonus[-1]) == BONUS_WINDOW
# 派奖金额是否 = 50% / 100%
bonus_dev = []
for iss in has_bonus:
    row = lvp.loc[iss]
    for lvl, mult in (("三等奖", "0.5"), ("四等奖", "0.5"), ("五等奖", "0.5"),
                      ("六等奖", "0.5"), ("七等奖", "1")):
        exp_b = dec(row[lvl]) * D(mult)
        got = dec(row[lvl + "派奖"])
        if got != exp_b:
            bonus_dev.append((iss, lvl, str(row[lvl]), str(exp_b), str(got)))
log("[官方数据校验] 派奖额 != 规则比例 的 (期,奖级,基础,应派,实派):", bonus_dev)
OUT["bonus_amount_deviations"] = bonus_dev

# 抽检：按官方公布单注额（含派奖）直接算一组 5+12 的固定奖回收
def official_fixed_payout(iss, front_hit):
    row = lvp.loc[iss]
    per = {}
    for lvl, conds in ERA3_LEVELS.items():
        if lvl in ("一等奖", "二等奖"):
            continue
        for c in conds:
            amt = dec(row[lvl])
            if lvl + "派奖" in lvp.columns and pd.notna(row.get(lvl + "派奖")):
                amt += dec(row[lvl + "派奖"])
            per[c] = amt
    return sum(D(n) * per.get((front_hit, bh), D(0)) for bh, n in BACK_HIT_TICKETS.items()), per


log("\n[官方数据抽检] 用官方逐期单注额(含派奖)直接算 R(3)/R(4)：")
spot = []
log("    目标期 26117 是否已开奖: %s (数据最大期号 %s)" % (
    26117 in set(dr.issue), dr.issue.max()))
for iss in (26014, 26049, 26050, 26051, 26058, 26066, 26067, 26116):
    if iss not in set(dr.issue):
        continue
    r3, per = official_fixed_payout(iss, 3)
    r4, _ = official_fixed_payout(iss, 4)
    spot.append(dict(issue=int(iss), R3=str(r3), R4=str(r4)))
    log("    期号 %-6d 官方单注表-> R3=%-10s R4=%-10s   六等奖单注=%s" % (
        iss, r3, r4, per.get((3, 1))))
OUT["official_spot_check"] = spot

# ===========================================================================
# 6. 每期期望净收益：用官方 a/b + 官方档位/派奖 独立重算，与 required_floating_check 对比
# ===========================================================================
chk = json.load(open(V3_CHECK, encoding="utf-8"))
per_issue = {int(r["issue"]): r for r in chk["per_issue"]}
log("\n================ 逐期 E[净收益] 独立重算（官方 a/b + 官方档位/派奖） ================")
mismatch = []
rows = []
for _, row in dr.iterrows():
    iss = int(row.issue)
    if iss not in per_issue:
        continue
    a = dec(row["amt_一等奖"])
    b = dec(row["amt_二等奖"])
    obs = tuple(row["amt_" + f] for f in FIXED)
    tier = "base" if obs == BASE_PAT else "high"
    bonus = "exact" if int(iss) in has_bonus else "none"
    R, _ = R_table(tier, bonus, a, b)
    _, _, _, e_net, _ = expect(R)
    got = dec(per_issue[iss]["E_net"])
    d = got - e_net
    rows.append(dict(issue=iss, cell=per_issue[iss]["cell"], claimed=str(got),
                     mine=str(e_net), diff=str(d)))
    if abs(d) > D("1e-9"):
        mismatch.append((iss, str(got), str(e_net), str(d)))
log("对比期数 =", len(rows), " 不一致 =", len(mismatch))
for m in mismatch[:10]:
    log("   MISMATCH", m)
OUT["per_issue_compare"] = rows
OUT["per_issue_mismatches"] = mismatch
maxabs = max((abs(dec(r["diff"])) for r in rows), default=D(0))
log("最大绝对偏差 =", str(maxabs))
OUT["per_issue_max_abs_diff"] = str(maxabs)

# 该逐期表中的 a_plus_20b 是否等于 a + 20b（原样校验其输入）
apb_bad = []
for _, row in dr.iterrows():
    iss = int(row.issue)
    if iss not in per_issue:
        continue
    apb = dec(per_issue[iss]["a_plus_20b"])
    if apb != dec(row["amt_一等奖"]) + D(20) * dec(row["amt_二等奖"]):
        apb_bad.append((iss, str(apb)))
log("逐期 a_plus_20b 与官方 a+20b 不符的期数 =", len(apb_bad), apb_bad[:5])
OUT["a_plus_20b_mismatches"] = apb_bad

# 盈亏平衡阈值：E[net]=0 <=> c0 + (0.8/324632)*(a+20b) = 0
# 推导：k=5 的总奖金 = a + 20b + 45*c5，只要它 > 10000 就整体课税 20%，
# 于是 E[net] = [固定奖项贡献] - 132 + 0.8*P5*(a+20b)，对 (a+20b) 严格线性。
log("\n================ 盈亏平衡阈值（A/B/C/D，由本文件独立推导） ================")
thr = {}
APB_TYPICAL = FIRST + D(20) * SECOND                      # pair_q0.50 口径
APB_P50 = dec(v3["floating_inputs"]["p50"]["first"]) + D(20) * dec(v3["floating_inputs"]["p50"]["second"])
log("typical 口径: pair_q0.50 a+20b = %s ; p50(边际分位) a+20b = %s" % (APB_TYPICAL, APB_P50))
for cell, cfg in CELLS.items():
    R, _ = R_table(cfg["tier"], cfg["bonus"], D(0), D(0))   # a=b=0，仅固定奖项
    e_gross0, e_tax0, e_after0, e_net0, _ = expect(R)       # e_net0 已扣 132
    c0 = e_net0
    coeff = D("0.8") * PROB[5]
    thrs = (-c0) / coeff
    # 校验线性关系：用 pair_q0.50 代入应等于 E[net]
    Rq, _ = R_table(cfg["tier"], cfg["bonus"], FIRST, SECOND)
    lin = c0 + coeff * APB_TYPICAL
    thr[cell] = dict(c0=str(c0), coeff=str(coeff), threshold=str(thrs),
                     lin_check_at_pair_q050=str(lin),
                     E_net_pair_q050=str(mine[cell]["E_net"]),
                     multiple_of_pair_q050=str(thrs / APB_TYPICAL),
                     multiple_of_p50_marginal=str(thrs / APB_P50))
    log("cell %s: c0=%-28s coeff=0.8*P5  a+20b 盈亏平衡=%s" % (
        cell, c0.quantize(D("1e-9")), thrs.quantize(D("1e-2"))))
    log("        线性校验 c0+coeff*(a+20b)=%s  vs 四格 E_net=%s  (差 %s)" % (
        lin.quantize(D("1e-9")), mine[cell]["E_net"].quantize(D("1e-9")),
        (lin - mine[cell]["E_net"]).quantize(D("1e-9"))))
    log("        倍数: /pair_q0.50 = %s ; /p50边际 = %s (被检验产物报 %s)" % (
        (thrs / APB_TYPICAL).quantize(D("1e-6")), (thrs / APB_P50).quantize(D("1e-6")),
        v3["cells"][cell]["break_even"]["required_multiple_of_typical"][:12]))
OUT["break_even_threshold"] = thr
claimed_thr = chk["thresholds"]
claimed_c0 = {c: dec(v3["cells"][c]["break_even"]["C0_all_non_floating_terms"]) for c in "ABCD"}
claimed_coef = {c: dec(v3["cells"][c]["break_even"]["coefficient_on_a_plus_20b"]) for c in "ABCD"}
for cell in "ABCD":
    dm = dec(claimed_thr[cell]) - dec(thr[cell]["threshold"])
    dc0 = claimed_c0[cell] - dec(thr[cell]["c0"])
    dcf = claimed_coef[cell] - dec(thr[cell]["coeff"])
    log("   vs required_floating_check.thresholds[%s]=%-24s diff=%s | C0 diff=%.3e | coeff diff=%.3e" % (
        cell, claimed_thr[cell][:20], dm.quantize(D("1e-9")), float(dc0), float(dcf)))
    thr[cell].update(claimed=claimed_thr[cell], diff=str(dm),
                     c0_diff=str(dc0), coeff_diff=str(dcf))
OUT["all_thresholds_match"] = all(abs(dec(thr[c]["diff"])) < D("1e-6") for c in "ABCD")

# era3 实测 a+20b 上限 vs 最低盈亏平衡阈值
apb_e3 = (dr["amt_一等奖"] + 20 * dr["amt_二等奖"]).dropna()
log("\n[边界可达性] era3 实测 (a+20b): 中位 %s / 最大 %s；四格中最低盈亏平衡阈值 %s" % (
    D(str(apb_e3.median())).quantize(D("1")), D(str(apb_e3.max())).quantize(D("1")),
    min(dec(thr[c]["threshold"]) for c in "ABCD").quantize(D("1e-2"))))
OUT["era3_a_plus_20b_max"] = str(apb_e3.max())
OUT["era3_a_plus_20b_median"] = str(apb_e3.median())
OUT["min_threshold"] = str(min(dec(thr[c]["threshold"]) for c in "ABCD"))

# 官方公布口径（六等奖派奖=7）对 12 个基础档派奖期的逐期影响
rows_floor = []
for _, row in dr.iterrows():
    iss = int(row.issue)
    if iss not in has_bonus or iss not in per_issue:
        continue
    if tuple(row["amt_" + f] for f in FIXED) != BASE_PAT:
        continue
    a, b = dec(row["amt_一等奖"]), dec(row["amt_二等奖"])
    Re, _ = R_table("base", "exact", a, b)
    Rf, _ = R_table("base", "official_floor", a, b)
    _, _, _, n_e, _ = expect(Re)
    _, _, _, n_f, _ = expect(Rf)
    rows_floor.append(dict(issue=iss, E_net_exact=str(n_e), E_net_official=str(n_f),
                           diff=str(n_f - n_e)))
log("\n[口径B影响] 基础档派奖期（官方 15->22，而非 15->22.5）共 %d 期；"
    "E[净收益] 每期下降 %s 元" % (len(rows_floor),
                              (dec(rows_floor[0]["diff"])).quantize(D("1e-6")) if rows_floor else "n/a"))
OUT["floor_variant_issues"] = rows_floor

# ===========================================================================
# 7. 课税口径敏感性：整组汇总（被检验口径）vs 逐注代扣
#    逐注下仅 k=5 的 a(1 注) 与 b(20 注) 超过 1 万元 -> 只有 P5 部分被课税；
#    k=4 的 三等奖 5000/6666/7500/9999 均 <= 1 万，免。
# ===========================================================================
log("\n================ 课税口径敏感性（同一人同一期同一游戏汇总 vs 逐注） ================")
taxsens = {}
for cell, cfg in CELLS.items():
    R, t = R_table(cfg["tier"], cfg["bonus"], FIRST, SECOND)
    eg = sum(PROB[k] * R[k] for k in range(6))
    # 逐注：k=5 时 1 注一等 a、20 注二等 b 各自 >10000 需课税，其余固定奖单注 <10000
    per_note_tax = PROB[5] * TAX_RATE * (FIRST + D(20) * SECOND)
    e_net_pernote = eg - per_note_tax - COST
    taxsens[cell] = dict(E_net_aggregate=str(mine[cell]["E_net"]),
                         E_net_per_note=str(e_net_pernote),
                         delta=str(e_net_pernote - mine[cell]["E_net"]),
                         ROI_per_note=str(e_net_pernote / COST))
    log("cell %s: 汇总口径 E[net]=%-24s / 逐注口径 E[net]=%-24s (差 +%s 元) "
        "两者均为负 = %s" % (
            cell, mine[cell]["E_net"].quantize(D("1e-6")), e_net_pernote.quantize(D("1e-6")),
            (e_net_pernote - mine[cell]["E_net"]).quantize(D("1e-6")),
            e_net_pernote < 0 and mine[cell]["E_net"] < 0))
OUT["tax_basis_sensitivity"] = taxsens

# ===========================================================================
OUT["cells"] = {c: dict(tier=mine[c]["tier"], bonus=mine[c]["bonus"],
                        R3=str(mine[c]["R3"]), R4=str(mine[c]["R4"]),
                        R=sorted((k, str(v)) for k, v in mine[c]["R"].items()),
                        E_gross=str(mine[c]["E_gross"]), E_tax=str(mine[c]["E_tax"]),
                        E_net_after_tax=str(mine[c]["E_net_after_tax"]),
                        E_net=str(mine[c]["E_net"]), ROI=str(mine[c]["ROI"]))
                for c in "ABCD"}

json.dump(OUT, open(os.path.join(RES, "recheck_lens1.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1, default=str)
log("\n-> 写出", os.path.join(RES, "recheck_lens1.json"))
