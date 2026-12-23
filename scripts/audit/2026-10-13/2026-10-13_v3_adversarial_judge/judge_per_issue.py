# -*- coding: utf-8 -*-
"""逐期官方数据独立核验：档位判据 / 派奖窗口 / 逐期 E[net] / 半元截断问题。"""
import json, glob, sys
from decimal import Decimal
from fractions import Fraction as F
import pandas as pd
sys.stdout.reconfigure(encoding="utf-8")

SRC = "outputs/2026-10-13_5plus12_profitability_verification/sources"
DATA = "outputs/2026-10-13_5plus12_profitability_verification/data"

# ---- 官方原始 JSON：精确金额（保留 .5）----
raw = {}
for f in sorted(glob.glob(SRC + "/official_api_page_*.json")):
    j = json.load(open(f, encoding="utf-8"))
    for rec in j["value"]["list"]:
        n = rec.get("lotteryDrawNum")
        if not n:
            continue
        d = {}
        def _d(x):
            t = str(x).strip().replace(",", "")
            if t in ("", "-", "--", "---", "None"):
                return None
            try:
                return Decimal(t)
            except Exception:
                return None
        for pl in rec.get("prizeLevelList", []) or []:
            cnt = _d(pl.get("stakeCount"))
            d[pl["prizeLevel"]] = (_d(pl.get("stakeAmount")),
                                   int(cnt) if cnt is not None else 0,
                                   _d(pl.get("totalPrizeamount")))
        raw[int(n)] = d
print("原始 JSON 覆盖期数:", len(raw), "范围", min(raw), "-", max(raw))

dr = pd.read_csv(DATA + "/official_dlt_draws.csv")
dr["issue"] = dr["issue"].astype(int)
lv = pd.read_csv(DATA + "/official_dlt_prize_levels.csv")
lv["issue"] = lv["issue"].astype(int)

ERA3 = sorted([i for i in dr.issue if i >= 26014])
print("era3 期数:", len(ERA3))

# ---- 1. 档位判据：pool_before = 上一期 pool_after >= 8e8 ----
pool = dict(zip(dr.issue, dr.pool_after))
prev_after = {}
issues_sorted = sorted(pool)
for i in range(1, len(issues_sorted)):
    prev_after[issues_sorted[i]] = pool[issues_sorted[i - 1]]

BASIC = {"三": 5000, "四": 300, "五": 150, "六": 15, "七": 5}
HIGH = {"三": 6666, "四": 380, "五": 200, "六": 18, "七": 7}
NAME = {"三": "三等奖", "四": "四等奖", "五": "五等奖", "六": "六等奖", "七": "七等奖"}

TIER_OK = {"by_pool_before": 0, "by_pool_after": 0}
rows = []
for iss in ERA3:
    d = raw[iss]
    tier_obs = None
    for lv_short, lv_name in NAME.items():
        amt = d[lv_name][0]
        tier_obs = "上浮" if amt == HIGH[lv_short] else ("基础" if amt == BASIC[lv_short] else "??")
        if tier_obs == "??":
            print("  异常档位", iss, lv_name, amt)
        break
    pb = prev_after.get(iss)
    tier_pb = "上浮" if (pb is not None and pb >= 8e8) else "基础"
    pa = pool[iss]
    tier_pa = "上浮" if pa >= 8e8 else "基础"
    TIER_OK["by_pool_before"] += (tier_pb == tier_obs)
    TIER_OK["by_pool_after"] += (tier_pa == tier_obs)
    rows.append((iss, tier_obs, tier_pb, tier_pa, pb, pa, d))
print("档位判据 pool_before 命中 %d/%d ; pool_after 命中 %d/%d" % (
    TIER_OK["by_pool_before"], len(ERA3), TIER_OK["by_pool_after"], len(ERA3)))

# ---- 2. 派奖窗口 ----
bonus_issues = []
for iss in ERA3:
    d = raw[iss]
    has = any(k.endswith("派奖") for k in d)
    if has:
        bonus_issues.append(iss)
print("派奖期号:", bonus_issues[0], "-", bonus_issues[-1], "共", len(bonus_issues),
      "连续 =", bonus_issues == list(range(bonus_issues[0], bonus_issues[-1] + 1)))

# ---- 3. 半元截断：raw vs CSV ----
print("\n[半元截断核验] 2026 派奖期 六等奖派奖 raw vs CSV:")
raw_frac, csv_round = [], []
for iss in bonus_issues:
    r_amt = raw[iss]["六等奖派奖"][0]
    c_amt = lv[(lv.issue == iss) & (lv.level == "六等奖派奖")].stake_amount.iloc[0]
    if r_amt != c_amt:
        raw_frac.append((iss, str(r_amt), float(c_amt), raw[iss]["六等奖派奖"][2], raw[iss]["六等奖派奖"][1]))
print("  raw != CSV 的期数:", len(raw_frac))
for x in raw_frac:
    print("   ", x[0], "raw stakeAmount=", x[1], " CSV=", x[2], " raw total=", x[3], " cnt=", x[4],
          " -> cnt*raw =", x[3][0] * x[4] if False else Decimal(x[4]) * Decimal(x[1]))
# 全历史 stakeAmount 含小数点的行数
frac_rows = 0
for f in sorted(glob.glob(SRC + "/official_api_page_*.json")):
    j = json.load(open(f, encoding="utf-8"))
    for rec in j["value"]["list"]:
        for pl in rec.get("prizeLevelList", []) or []:
            s = str(pl["stakeAmount"]).replace(",", "")
            if "." in s and Decimal(s) % 1 != 0:
                frac_rows += 1
print("  原始接口中 stakeAmount 为非整数的行数（全历史）:", frac_rows)

# ---- 4. 逐期 E[net] 与产物 per_issue 对比 ----
ART = json.load(open("outputs/2026-10-13_5plus12_v3_bonus/results/four_cell_v3.json", encoding="utf-8"))
PI = json.load(open("outputs/2026-10-13_5plus12_v3_bonus/results/required_floating_check.json", encoding="utf-8"))["per_issue"]
C35 = 324632
P5 = F(1, C35)
c0 = {}
for nm in "ABCD":
    art = ART["cells"][nm]["cells_by_scenario"]["pair_q0.50"]
    a, b = Decimal(art["first"]), Decimal(art["second"])
    enet = Decimal(art["expected_net_profit"])
    c0[nm] = enet - Decimal("0.8") * Decimal(P5.numerator) / Decimal(P5.denominator) * (a + 20 * b)
mism = 0
worst = 0.0
ap20_ok = 0
for row in PI:
    iss, cell, ap20, e_net = row["issue"], row["cell"], Decimal(str(row["a_plus_20b"])), Decimal(str(row["E_net"]))
    d = raw[iss]
    a1 = d["一等奖"][0]
    a2 = d["二等奖"][0]
    if a1 + 20 * a2 == ap20:
        ap20_ok += 1
    mine = c0[cell] + Decimal("0.8") * Decimal(P5.numerator) / Decimal(P5.denominator) * ap20
    dv = abs(mine - e_net)
    if dv > Decimal("1e-9"):
        mism += 1
        if dv > worst:
            worst = dv
            print("  分歧", iss, cell, mine, e_net, dv)
print("\n[逐期] 期数 %d ; a+20b 与官方一致 %d ; E_net 不一致 %d (最大偏差 %.3e)" % (len(PI), ap20_ok, mism, float(worst)))

# ---- 5. 逐期：产品 cell 分类 vs 官方实际 R3/R4 ----
def per_note(iss, lv_name, pn_name):
    d = raw[iss]
    v = d[lv_name][0]
    if pn_name in d:
        v += d[pn_name][0]
    return v
print("\n[逐期 R3/R4 直接从官方原始金额重建] 与四格模型比对:")
bad = 0
for iss in ERA3:
    d = raw[iss]
    bonus = any(k.endswith("派奖") for k in d)
    tier = "上浮" if d["三等奖"][0] == 6666 else "基础"
    pn = {}
    for c, lv_name in {(3, 2): "五等奖", (3, 1): "六等奖", (3, 0): "七等奖",
                       (4, 2): "三等奖", (4, 1): "四等奖", (4, 0): "五等奖"}.items():
        pn[c] = per_note(iss, lv_name, lv_name + "派奖")
    R3 = pn[(3, 2)] + 20 * pn[(3, 1)] + 45 * pn[(3, 0)]
    R4 = pn[(4, 2)] + 20 * pn[(4, 1)] + 45 * pn[(4, 0)]
    cell = {"基础": "A", "上浮": "B"}[tier] if not bonus else {"基础": "C", "上浮": "D"}[tier]
    art = ART["cells"][cell]["cells_by_scenario"]["pair_q0.50"]
    if R3 != Decimal(art["payout_front3"]) or R4 != Decimal(art["payout_front4"]):
        bad += 1
        if bad <= 12:
            print("  ", iss, "cell", cell, "官方 R3/R4 =", R3, R4, " 模型 =", art["payout_front3"], art["payout_front4"])
print("  逐期官方 R3/R4 与模型四格不符的期数: %d / %d" % (bad, len(ERA3)))

json.dump({"tier_match_pool_before": TIER_OK["by_pool_before"],
           "tier_match_pool_after": TIER_OK["by_pool_after"],
           "n_era3": len(ERA3),
           "bonus_issues": bonus_issues,
           "raw_minus_csv_sixth_bonus": [[x[0], x[1], x[2]] for x in raw_frac],
           "frac_rows_all_history": frac_rows,
           "per_issue_ap20_ok": ap20_ok, "per_issue_mismatch": mism,
           "per_issue_R3R4_mismatch": bad},
          open("outputs/2026-10-13_v3_adversarial_judge/results/judge_per_issue.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
