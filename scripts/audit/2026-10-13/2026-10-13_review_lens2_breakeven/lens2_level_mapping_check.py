# -*- coding: utf-8 -*-
"""镜头 2 附加独立核查：era3 的 (前区命中, 后区命中) -> 奖级 映射，用官方逐期
中奖注数的**比值**反推验证（不依赖被检验模块的 LEVEL_CONDITIONS）。

方法：一注中奖概率 = 对应组合数 / (C(35,5)*C(12,2)) = n_combo / 21,425,712。
因此 各奖级中奖注数 / 一等奖中奖注数 ≈ 该奖级组合数 / 1。
若 2026 映射与 era3 声明一致，则（把 103 期注数汇总以降噪）：
  三等奖/一等奖 ≈ 195, 四等奖 ≈ 3000, 五等奖 ≈ 11100, 六等奖 ≈ 127600, 七等奖 ≈ 1287281
若某奖级实际对应别的 (k,后) 集合，该比值会明显偏离。
"""
from __future__ import annotations

import json
import math
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DRAWS = os.path.join(os.path.dirname(HERE), "2026-10-13_5plus12_profitability_verification",
                     "data", "official_dlt_draws.csv")

C35_5 = math.comb(35, 5)
C12_2 = math.comb(12, 2)
TOTAL = C35_5 * C12_2

# 假设的 era3 映射（前区命中, 后区命中）-> 奖级
HYPOTHESIS = {
    "一等奖": [(5, 2)],
    "二等奖": [(5, 1)],
    "三等奖": [(5, 0), (4, 2)],
    "四等奖": [(4, 1)],
    "五等奖": [(4, 0), (3, 2)],
    "六等奖": [(3, 1), (2, 2)],
    "七等奖": [(3, 0), (2, 1), (1, 2), (0, 2)],
}


def n_combos(hits):
    """(前区命中 k, 后区命中 j) 对应的注数。"""
    k, j = hits
    return math.comb(5, k) * math.comb(30, 5 - k) * math.comb(2, j) * math.comb(10, 2 - j)


def main():
    d = pd.read_csv(DRAWS)
    d = d[(d.issue >= 26014)].copy()
    levels = ["一等奖", "二等奖", "三等奖", "四等奖", "五等奖", "六等奖", "七等奖"]
    agg = {l: float(d["cnt_" + l].sum()) for l in levels}
    ref = agg["一等奖"]
    print("=" * 78)
    print("独立核查：era3 奖级映射（官方逐期中奖注数比值反推；%d 期汇总）" % len(d))
    print("=" * 78)
    print("汇总中奖注数：", {k: int(v) for k, v in agg.items()})
    rows = {}
    for l in levels:
        pred = sum(n_combos(c) for c in HYPOTHESIS[l])
        obs_ratio = agg[l] / ref
        print("  %s: 预测注数比 = %10d ; 实测比 = %12.1f ; 相对差 = %+7.2f%%"
              % (l, pred, obs_ratio, 100.0 * (obs_ratio / pred - 1.0)))
        rows[l] = {"predicted_n": pred, "observed_ratio": obs_ratio,
                   "rel_err": obs_ratio / pred - 1.0}
    # 若把七等奖里的 (0,2) 换成别的组合，比值会怎样（反例对照）
    print("\n对照：几个“错误映射”的预测比（用于确认本检验有分辨力）")
    for name, conds in [("三等奖只算(5,0)", [(5, 0)]),
                        ("三等奖=(5,0)+(4,2)+(4,1)", [(5, 0), (4, 2), (4, 1)]),
                        ("六等奖=(3,1)", [(3, 1)]),
                        ("七等奖去掉(0,2)", [(3, 0), (2, 1), (1, 2)])]:
        pred = sum(n_combos(c) for c in conds)
        lv = "三等奖" if "三等奖" in name else ("六等奖" if "六" in name else "七等奖")
        obs = agg[lv] / ref
        print("    %-28s 预测比 = %9d ; 实测比 = %12.1f ; 相对差 = %+8.1f%%"
              % (name, pred, obs, 100.0 * (obs / pred - 1.0)))
    out = {"issues": int(len(d)), "level_counts": {k: int(v) for k, v in agg.items()},
           "ratios": rows}
    with open(os.path.join(HERE, "lens2_level_mapping_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n[write] %s" % os.path.join(HERE, "lens2_level_mapping_check.json"))


if __name__ == "__main__":
    main()
