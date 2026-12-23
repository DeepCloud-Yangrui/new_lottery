# -*- coding: utf-8 -*-
"""镜头 2 配套独立核查：四格固定奖金额与历史 (a+20b) 分布，全部来自原始官方数据。

数据源（原始材料，非被检验模块）：
  outputs/2026-10-13_5plus12_profitability_verification/data/official_dlt_draws.csv
  outputs/2026-10-13_5plus12_profitability_verification/data/official_dlt_prize_levels.csv

核查内容：
  (a) 8 亿奖池档规则：开奖前奖池（= 上一期 pool_after）>= 8e8 是否与 三等奖 5000/6666 一一对应；
  (b) 派奖实际金额：三至六等奖 +50%、七等奖 +100%，是否按**当日适用档位**加价；
  (c) 逐期把 (a)(b) 转成四格，与我镜头的 R(k) 表比对；
  (d) 从原始数据独立算逐期 a+20b（a=一等奖单注基本、b=二等奖单注基本），看历史最大能到多少、
      与四个盈亏平衡阈值差多远；并与被检验产物的 required_floating_check.json 逐期比对。
"""
from __future__ import annotations

import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.dirname(HERE)                      # outputs/
BASE = os.path.join(OUTDIR, "2026-10-13_5plus12_profitability_verification", "data")
DRAWS = os.path.join(BASE, "official_dlt_draws.csv")
LEVELS = os.path.join(BASE, "official_dlt_prize_levels.csv")
CHECKED = os.path.join(OUTDIR, "2026-10-13_5plus12_v3_bonus", "results", "required_floating_check.json")

ERA3_START = 26014
THRESHOLD = 800_000_000
BASE_AMT = {"三等奖": 5000, "四等奖": 300, "五等奖": 150, "六等奖": 15, "七等奖": 5}
HIGH_AMT = {"三等奖": 6666, "四等奖": 380, "五等奖": 200, "六等奖": 18, "七等奖": 7}
BONUS_MULT = {"三等奖": 1.5, "四等奖": 1.5, "五等奖": 1.5, "六等奖": 1.5, "七等奖": 2.0}
BACK_HIT_TICKETS = {2: 1, 1: 20, 0: 45}
# era3 奖级 -> (前区, 后区)
ERA3_LEVELS = {("一等奖", (5, 2), False), ("二等奖", (5, 1), False),
               ("三等奖", (5, 0), False), ("三等奖", (4, 2), False),
               ("四等奖", (4, 1), False), ("五等奖", (4, 0), False),
               ("五等奖", (3, 2), False), ("六等奖", (3, 1), False),
               ("六等奖", (2, 2), False), ("七等奖", (3, 0), False),
               ("七等奖", (2, 1), False), ("七等奖", (1, 2), False),
               ("七等奖", (0, 2), False)}


def payout_from_observed(amounts, k):
    """用“官方实测单注奖金 dict”算整组回收。"""
    tbl = {}
    for level, cond, _ in ERA3_LEVELS:
        if cond[0] != k:
            continue
        if level not in amounts:
            return None
        tbl[cond] = amounts[level]
    return sum(n * tbl.get((k, bh), 0) for bh, n in BACK_HIT_TICKETS.items())


def main():
    d = pd.read_csv(DRAWS)
    d = d[d["issue"] >= ERA3_START].sort_values("issue").reset_index(drop=True)
    lv = pd.read_csv(LEVELS)
    lv = lv[lv["issue"] >= ERA3_START]

    # 上一期 pool_after = 本期开奖前奖池
    full = pd.read_csv(DRAWS).sort_values("issue").reset_index(drop=True)
    prev_pool = {}
    for i in range(1, len(full)):
        prev_pool[int(full.loc[i, "issue"])] = float(full.loc[i - 1, "pool_after"])
    # era3 第一期的开奖前奖池（来自上一期，须从全表取）

    per_issue = {}
    for r in d.itertuples():
        per_issue[int(r.issue)] = {"pool_after": float(r.pool_after)}

    lv_by_issue = {}
    for r in lv.itertuples():
        amt = None if pd.isna(r.stake_amount) else float(r.stake_amount)
        cnt = None if pd.isna(r.stake_count) else float(r.stake_count)
        tot = None if pd.isna(r.total_amount) else float(r.total_amount)
        # stake_amount 展示值可能被取整（例：六等奖派奖展示 7 而总额/注数 = 7.5），
        # 以 total_amount / stake_count 为准，展示值仅作兜底。
        if cnt and tot:
            amt = tot / cnt
        lv_by_issue.setdefault(int(r.issue), {})[r.level] = (amt, cnt)

    rows = []
    mismatch_tier = []
    for r in d.itertuples():
        iss = int(r.issue)
        pb = prev_pool.get(iss)
        high = (pb is not None and pb >= THRESHOLD)
        amt = {}
        bonus_amt = {}
        for lvl in BASE_AMT:
            v = lv_by_issue.get(iss, {}).get(lvl, (None, None))
            amt[lvl] = v[0]
            bv = lv_by_issue.get(iss, {}).get(lvl + "派奖", (None, None))
            bonus_amt[lvl] = bv
        expect_tier = HIGH_AMT if high else BASE_AMT
        tier_ok = all(amt[l] == expect_tier[l] for l in BASE_AMT)
        if not tier_ok:
            mismatch_tier.append((iss, pb, {l: amt[l] for l in BASE_AMT}))
        bonus_on = any(bonus_amt[l][0] for l in bonus_amt if bonus_amt[l][0])
        eff = {}
        for l in BASE_AMT:
            base = amt[l]
            eff[l] = base
            if bonus_on and bonus_amt[l][0] is not None:
                eff[l] = base + bonus_amt[l][0]
        # 派奖金额是否等于 "适用档位 × (mult-1)"
        bonus_ok = True
        if bonus_on:
            for l in BASE_AMT:
                if bonus_amt[l][0] is None:
                    continue
                want = amt[l] * (BONUS_MULT[l] - 1)
                if abs(bonus_amt[l][0] - want) > 0.51:
                    bonus_ok = False
        # 一、二等奖是否也有派奖（2026 公告不含浮动奖派奖）
        floating_bonus = [lvl for lvl in ("一等奖派奖", "二等奖派奖", "一等奖基本派奖", "二等奖基本派奖")
                          if lv_by_issue.get(iss, {}).get(lvl, (None, None))[0]]
        cell = ("B" if high else "A") if not bonus_on else ("D" if high else "C")
        a = float(r.__getattribute__("amt_一等奖"))
        b = float(r.__getattribute__("amt_二等奖"))
        rows.append({"issue": iss, "pool_before": pb, "cell": cell,
                     "tier_ok": tier_ok, "bonus_on": bonus_on, "bonus_ok": bonus_ok,
                     "floating_bonus": floating_bonus,
                     "a": a, "b": b, "a_plus_20b": a + 20 * b,
                     "eff": dict(eff),
                     "R0": payout_from_observed(eff, 0), "R1": payout_from_observed(eff, 1),
                     "R2": payout_from_observed(eff, 2), "R3": payout_from_observed(eff, 3),
                     "R4": payout_from_observed(eff, 4)})

    df = pd.DataFrame(rows)
    print("=" * 78)
    print("独立核查：era3 逐期奖池档 / 派奖 / 固定奖实测（共 %d 期：%d–%d）"
          % (len(df), df.issue.min(), df.issue.max()))
    print("=" * 78)
    print("\n[a] 8 亿档规则核对：pool_before >= 8e8 与 三等奖=6666 不一致的期数 = %d"
          % len(mismatch_tier))
    for m in mismatch_tier[:10]:
        print("     ", m)
    print("\n[b] 派奖实际金额核对：派奖额 != 适用档位×(倍率-1) 的期数 = %d"
          % int((~df.bonus_ok).sum()))
    print("     派奖起止期 =", sorted(df[df.bonus_on].issue.tolist())[:1],
          "~", sorted(df[df.bonus_on].issue.tolist())[-1:],
          " 共 %d 期" % int(df.bonus_on.sum()))
    fb = [x for x in df.floating_bonus if x]
    print("     一/二等奖派奖行出现的期数 = %d（2026 公告无浮动奖派奖）" % len(fb))
    print("\n     c5 = k=5 时 45 注三等奖的单注实测值（= 该期三等奖 + 三等奖派奖）：")
    for cell in "ABCD":
        sub = df[df.cell == cell]
        print("     %s: %s" % (cell, sorted(set(sub.eff.apply(lambda e: e["三等奖"]).tolist()))))

    print("\n[c] 四格逐期固定奖（实测）与我的 R(k) 表比对")
    my_R = {"A": {0: 5, 1: 5, 2: 115, 3: 675, 4: 17750},
            "B": {0: 7, 1: 7, 2: 158, 3: 875, 4: 23266},
            "C": {0: 10, 1: 10, 2: 222.5, 3: 1125, 4: 26625},
            "D": {0: 14, 1: 14, 2: 307, 3: 1470, 4: 34899}}
    bad = 0
    for cell in "ABCD":
        sub = df[df.cell == cell]
        vals = {}
        for k in range(5):
            uniq = sorted(set(sub["R%d" % k].tolist()))
            vals[k] = [round(u, 4) for u in uniq]
            dev = max(abs(u - my_R[cell][k]) for u in uniq)
            if dev > 1e-4:
                bad += 1
                print("     !! %s k=%d 官方实测 %s vs 我的表 %s（偏差 %.3e）"
                      % (cell, k, uniq, my_R[cell][k], dev))
            elif dev > 0:
                print("     ~  %s k=%d 与我的表一致（最大偏差 %.2e，来自官方总额取整/注数）"
                      % (cell, k, dev))
        print("     %s (n=%d): R(0..4) = %s" % (cell, len(sub), vals))
    print("     不一致条目 = %d" % bad)

    print("\n[d] 历史 (a + 20b) 分布（a=一等奖基本单注，b=二等奖基本单注）")
    print("     min = %.0f   median = %.0f   mean = %.0f   max = %.0f"
          % (df.a_plus_20b.min(), df.a_plus_20b.median(), df.a_plus_20b.mean(), df.a_plus_20b.max()))
    top = df.nlargest(5, "a_plus_20b")[["issue", "cell", "a", "b", "a_plus_20b"]]
    print(top.to_string(index=False))
    required = {"A": 39423148.75, "B": 34552201.25, "C": 28329830.00, "D": 19414307.50}
    print("\n     各格盈亏平衡阈值 vs 该格历史最大 a+20b：")
    for cell in "ABCD":
        sub = df[df.cell == cell]
        mx = sub.a_plus_20b.max()
        print("     %s: 阈值 %15.2f | 该格历史最大 %13.0f | 缺口 %12.0f (阈值/最大 = %.2fx)"
              % (cell, required[cell], mx, required[cell] - mx, required[cell] / mx))
    print("     全部 era3 期的 a+20b 最大值 = %.0f；四格中最小阈值 %.0f 对应倍数 = %.2fx"
          % (df.a_plus_20b.max(), min(required.values()), min(required.values()) / df.a_plus_20b.max()))
    print("     是否有任何一期 a+20b >= 19414307.5（最小阈值）：", bool((df.a_plus_20b >= 19414307.5).any()))
    n_exceed = {c: int((df[df.cell == c].a_plus_20b >= required[c]).sum()) for c in "ABCD"}
    print("     各格历史期数中已越过自身阈值的期数：", n_exceed)

    # 触及阈值所需的最小二等奖（把一等奖钉在 1000 万封顶）
    max_b = float(df.b.max())
    print("\n     把一等奖钉在 1000 万封顶后，触及阈值所需的最小二等奖单注：")
    for cell in "ABCD":
        b_min = (required[cell] - 10_000_000) / 20
        print("     %s: 需要 b >= %12.2f（历史最大二等奖 = %.0f，为其 %.2f 倍）"
              % (cell, b_min, max_b, b_min / max_b))
    print("     历史 max a = %.0f ; max b = %.0f" % (df.a.max(), max_b))

    # 与被检验产物的逐期比对
    with open(CHECKED, encoding="utf-8") as f:
        chk = json.load(f)
    mine = {int(r["issue"]): r for r in rows}
    diff = []
    for rec in chk["per_issue"]:
        iss = int(rec["issue"])
        if iss not in mine:
            diff.append((iss, "missing", None, None))
            continue
        d_a = mine[iss]["a"] + 20 * mine[iss]["b"] - float(rec["a_plus_20b"])
        if abs(d_a) > 1e-6:
            diff.append((iss, "a_plus_20b", mine[iss]["a_plus_20b"], float(rec["a_plus_20b"])))
        if mine[iss]["cell"] != rec["cell"]:
            diff.append((iss, "cell", mine[iss]["cell"], rec["cell"]))
    print("\n[e] 与被检验 required_floating_check.json 逐期比对：不一致条目 = %d" % len(diff))
    for x in diff[:10]:
        print("     ", x)

    summary = {
        "era3_issues": int(len(df)),
        "tier_mismatch": len(mismatch_tier),
        "bonus_amount_mismatch": int((~df.bonus_ok).sum()),
        "bonus_range": [int(df[df.bonus_on].issue.min()), int(df[df.bonus_on].issue.max())],
        "R_table_mismatch": bad,
        "a_plus_20b": {"min": float(df.a_plus_20b.min()), "median": float(df.a_plus_20b.median()),
                       "mean": float(df.a_plus_20b.mean()), "max": float(df.a_plus_20b.max())},
        "required": required,
        "exceed_counts": n_exceed,
        "per_issue_cross_check_mismatch": len(diff),
    }
    with open(os.path.join(HERE, "lens2_official_crosscheck.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n[write] %s" % os.path.join(HERE, "lens2_official_crosscheck.json"))


if __name__ == "__main__":
    main()
