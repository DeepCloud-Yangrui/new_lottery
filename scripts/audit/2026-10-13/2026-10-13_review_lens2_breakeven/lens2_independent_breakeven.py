# -*- coding: utf-8 -*-
"""镜头 2 独立复核：四格精确收益的盈亏平衡边界（a + 20b 零点）。

纪律：
  * 不 import tools/bonus_feasibility_v3、不 import tools/five_plus12_math，
    也不调用 prize_rules.group_payout —— R(k) 与期望全部在本文件内从零实现。
  * 奖级映射/固定奖金额只作为“原始规则事实”硬编码，并额外与 prize_rules 的
    常量做一次**抄写校验**（assert 相等），保证我没有抄错数字。
  * 数值求根：固定 b 二分求 a；换 b 重复；检验 a+20b 是否不变。

输出全部写到本目录（独立产物目录）。
"""
from __future__ import annotations

import json
import math
import os
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 60

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 1) 原始规则事实（硬编码，来自对 prize_rules.py 的阅读）
# ---------------------------------------------------------------------------

# 2026 起（era3）七奖级映射：奖级 -> {(前区命中, 后区命中)}
ERA3_LEVELS = {
    "一等奖": {(5, 2)},
    "二等奖": {(5, 1)},
    "三等奖": {(5, 0), (4, 2)},
    "四等奖": {(4, 1)},
    "五等奖": {(4, 0), (3, 2)},
    "六等奖": {(3, 1), (2, 2)},
    "七等奖": {(3, 0), (2, 1), (1, 2), (0, 2)},
}
ERA3_BASIC = {"三等奖": 5000, "四等奖": 300, "五等奖": 150,
              "六等奖": 15, "七等奖": 5}
ERA3_HIGH = {"三等奖": 6666, "四等奖": 380, "五等奖": 200,
             "六等奖": 18, "七等奖": 7}
ERA3_POOL_THRESHOLD = 800_000_000

# 2026 派奖：三至六等奖 +50%，七等奖 +100%（资格：单张单期 >= 18 元，本策略 132 元满足）
BONUS_MULT = {"三等奖": 1.5, "四等奖": 1.5, "五等奖": 1.5,
              "六等奖": 1.5, "七等奖": 2.0}

COST = Fraction(132)          # 一组 5+12：66 注 × 2 元
TAX_THRESHOLD = Fraction(10000)
TAX_RATE = Fraction(1, 5)

# 后区全包 66 注的后区命中分布（C(12,2) 分解验证见 verify_back_hit_distribution）
BACK_HIT_TICKETS = {2: 1, 1: 20, 0: 45}

# 四格定义：池档（base/high）× 派奖（off/on）
CELLS = {
    "A": ("base", False),
    "B": ("high", False),
    "C": ("base", True),
    "D": ("high", True),
}

CLAIMED = {
    "A": Decimal("39423148.75"),
    "B": Decimal("34552201.25"),
    "C": Decimal("28329830.00"),
    "D": Decimal("19414307.50"),
}
CLAIMED_C0 = {
    "A": Decimal("-97.1516024298282362798491830749895266024298282362798491830749"),
    "B": Decimal("-85.1479860272554769708469898223218906330860790063826116957047"),
    "C": Decimal("-69.8140171024421498804800512580398728406318539145863624041991"),
    "D": Decimal("-47.8432378816629291012592720372606520614110746938071416249783"),
}
CLAIMED_COEF = Decimal("0.00000246432884004041499297666280588481727001651100322827078045294")


def verify_back_hit_distribution():
    """自己枚举 C(12,2)=66 对，数“恰好命中 2/1/0 个后区号”的注数。"""
    winning = {1, 2}          # 不妨设后区开奖号为 1、2（其余 3..12 非开奖号）
    pairs = [(i, j) for i in range(1, 13) for j in range(i + 1, 13)]
    dist = {2: 0, 1: 0, 0: 0}
    for i, j in pairs:
        h = (i in winning) + (j in winning)
        dist[h] += 1
    return len(pairs), dist


def front_hit_probs():
    """超几何：35 选 5，我方固定 5 个前区号。"""
    tot = math.comb(35, 5)
    return {k: Fraction(math.comb(5, k) * math.comb(30, 5 - k), tot) for k in range(6)}


def cell_table(cell):
    """返回 {(前区,后区): 单注奖金 Fraction}。浮动奖 (5,2)/(5,1) 不在此表内。"""
    tier, bonus = CELLS[cell]
    amt = dict(ERA3_BASIC) if tier == "base" else dict(ERA3_HIGH)
    if bonus:
        for lv, mult in BONUS_MULT.items():
            amt[lv] = Fraction(amt[lv]) * Fraction(int(mult * 2), 2)
    tbl = {}
    for level, conds in ERA3_LEVELS.items():
        if level not in amt:          # 一等奖 / 二等奖 = 浮动奖，由 a、b 承担
            continue
        for c in conds:
            tbl[c] = Fraction(amt[level])
    return tbl, Fraction(amt["三等奖"])   # c5 = 前区中5后区中0 = 三等奖单注


def R(cell, k, a=None, b=None):
    """整组回收（一组 66 注的全部奖金）。

    k<5 时与 a、b 无关；k=5 时 = a + 20b + 45·c5。
    """
    tbl, c5 = cell_table(cell)
    if k < 5:
        return sum(n * tbl.get((k, bh), Fraction(0)) for bh, n in BACK_HIT_TICKETS.items())
    return (Fraction(a) if a is not None else Fraction(0)) \
        + 20 * (Fraction(b) if b is not None else Fraction(0)) \
        + BACK_HIT_TICKETS[0] * c5


def tax(gross):
    """同一人同一期同一游戏的全部奖金 = 一次中奖收入；<=1万免，>1万全额 20%。"""
    g = Fraction(gross)
    return Fraction(0) if g <= TAX_THRESHOLD else g * TAX_RATE


def expected_net(cell, a=None, b=None, p=None, ret_parts=False):
    p = front_hit_probs() if p is None else p
    tot = Fraction(0)
    parts = []
    for k in range(6):
        gross = R(cell, k, a, b)
        t = tax(gross)
        net = gross - t
        tot += p[k] * net
        parts.append({"k": k, "p": p[k], "gross": gross, "tax": t,
                      "net_contribution": p[k] * net, "taxed": t > 0})
    tot -= COST
    if ret_parts:
        return tot, parts
    return tot


def C0(cell, p=None):
    """扣掉 a+20b 那一项之后的全部固定项（含 -132 成本）。"""
    p = front_hit_probs() if p is None else p
    tot = Fraction(0)
    for k in range(6):
        gross = R(cell, k, None, None)
        t = tax(gross)
        tot += p[k] * (gross - t)
    return tot - COST


def bisect_root(cell, b_value, lo=0.0, hi=2.0e8, tol=1e-11):
    """固定 b，对 a 二分求 E[net] = 0。若在 a >= 0 内无符号变化则返回 None。"""
    n = 0

    def f(a):
        nonlocal n
        n += 1
        return float(expected_net(cell, a, b_value))

    flo, fhi = f(lo), f(hi)
    if not (flo < 0 < fhi):
        return None, n, flo, fhi
    for _ in range(400):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm == 0.0 or (hi - lo) < tol * max(1.0, abs(mid)):
            return mid, n, flo, fhi
        if fm < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), n, flo, fhi


def main():
    out = {}
    print("=" * 78)
    print("独立复核 · 镜头 2 · 盈亏平衡边界 (a + 20b)")
    print("=" * 78)

    # --- 0) 后区全包命中分布 ---
    n_pairs, dist = verify_back_hit_distribution()
    print("\n[0] 后区全包枚举：C(12,2)=%d 注，后区命中分布 = %s" % (n_pairs, dist))
    assert dist == BACK_HIT_TICKETS, "后区命中分布与假设不符"
    out["back_hit_distribution"] = {"n_pairs": n_pairs, "dist": dist}

    # --- 0b) 与 prize_rules 常量做抄写校验（只读常量，不调用其计算函数）---
    try:
        import prize_rules as pr
        assert pr.LEVEL_CONDITIONS["era3"] == ERA3_LEVELS, "era3 奖级映射抄写不一致"
        assert pr.BASIC_AMOUNT["era3"] == ERA3_BASIC, "era3 基础档抄写不一致"
        assert pr.ERA3_HIGH_AMOUNT == ERA3_HIGH, "era3 上浮档抄写不一致"
        assert pr.ERA3_POOL_THRESHOLD == ERA3_POOL_THRESHOLD, "奖池阈值抄写不一致"
        print("[0b] 抄写校验通过：era3 奖级映射 / 基础档 / 上浮档 / 8亿阈值 与 prize_rules.py 一致")
        out["transcription_check"] = "ok"
    except ImportError:
        out["transcription_check"] = "prize_rules 不可导入，仅用硬编码值"

    # --- 1) 前区命中概率 ---
    p = front_hit_probs()
    tot_p = sum(p.values())
    print("\n[1] 前区命中概率（超几何 C(5,k)C(30,5-k)/C(35,5)，1/324632 = %.12e）"
          % (1 / math.comb(35, 5)))
    for k in range(6):
        print("    p(k=%d) = %s  = %.18f" % (k, p[k], float(p[k])))
    print("    sum(p) = %s (must be 1)" % tot_p)
    assert tot_p == 1
    out["p_front"] = {str(k): str(float(p[k])) for k in range(6)}
    # 与被检验产物的 p 值对比
    claimed_p = {"0": Decimal("0.438977057098499223736415387269277212351216146282559944799034"),
                 "1": Decimal("0.422093324133172330515784026220458858030015525271692254614456"),
                 "2": Decimal("0.125064688632051060893565637398654476453337933413834742107987"),
                 "3": Decimal("0.0133997880677197565243106040069986939057147785800537223687129"),
                 "4": Decimal("0.000462061657507577811183124276103403238128095813105300771334927"),
                 "5": Decimal("0.00000308041105005051874122082850735602158752063875403533847556618")}
    print("    p 值与被检验产物逐项差：",
          {k: float(Decimal(float(p[int(k)])) - v) for k, v in claimed_p.items()})

    # --- 2) R(k)：整组回收 + 课税判定 ---
    print("\n[2] 六档整组回收 R(k) 与课税判定（阈值 10000 元，>10000 全额 20%）")
    r_tables = {}
    for cell in ("A", "B", "C", "D"):
        tier, bonus = CELLS[cell]
        tbl, c5 = cell_table(cell)
        print("\n  --- Cell %s：池档=%s，派奖=%s，c5(三等奖单注)=%s ---"
              % (cell, tier, "on" if bonus else "off", c5))
        rows = {}
        for k in range(6):
            gross = R(cell, k, None, None)     # k=5 只看固定部分
            note = ""
            if k == 5:
                gross_fixed = BACK_HIT_TICKETS[0] * c5
                row = {"k": k, "gross_fixed_part": str(gross_fixed)}
                print("    k=5: R = a + 20b + 45*%s = a + 20b + %s  （浮动部分随 a,b 变）"
                      % (c5, gross_fixed))
                taxed = tax(gross_fixed + 0) > 0
                row["taxed_at_a+20b=0"] = taxed
                print("         即使 a+20b=0，R=%s %s 10000 ⇒ %s"
                      % (gross_fixed, ">" if gross_fixed > 10000 else "<=",
                         "课税" if taxed else "免税"))
            else:
                row = {"k": k, "gross": str(gross),
                       "tax": str(tax(gross)), "taxed": tax(gross) > 0}
                print("    k=%d: R = %s  %s 10000 ⇒ %s，税 = %s"
                      % (k, gross, ">" if gross > 10000 else "<=",
                         "课税" if tax(gross) > 0 else "免税", tax(gross)))
            rows[k] = row
        r_tables[cell] = rows
    out["R_tables"] = r_tables

    # --- 3) C0 与解析解 ---
    print("\n[3] 固定项 C0（= E[net] 中与 a、b 无关的部分，已含 -132 成本）与解析零点")
    coef = p[5] * (1 - TAX_RATE)
    print("    系数 dE[net]/d(a+20b) = p5 * 0.8 = %s = %s" % (coef, Decimal(coef.numerator) / Decimal(coef.denominator)))
    print("    被检验产物系数 = %s ；差 = %s" % (CLAIMED_COEF, Decimal(coef.numerator) / Decimal(coef.denominator) - CLAIMED_COEF))
    analytic = {}
    for cell in ("A", "B", "C", "D"):
        c0 = C0(cell, p)
        K = -c0 / coef
        analytic[cell] = K
        print("    %s: C0 = %s" % (cell, c0))
        print("        (对照被检验产物 C0 = %s, 差 = %.3e)" % (CLAIMED_C0[cell], float(Decimal(c0.numerator) / Decimal(c0.denominator) - CLAIMED_C0[cell])))
        print("        解析 K = -C0/coef = %s = %.6f" % (K, float(K)))
    out["coefficient"] = str(float(coef))
    out["C0"] = {c: str(float(C0(c, p))) for c in "ABCD"}

    # --- 4) 数值求根：固定 b 二分求 a，换 b 重复 ---
    print("\n[4] 数值求根（二分 a），每个格用 4 个不同的 b 值重复：")
    numeric = {}
    for cell in ("A", "B", "C", "D"):
        numeric[cell] = []
        print("\n  --- Cell %s ---" % cell)
        for b in (0.0, 100_000.0, 470_000.0, 1_000_000.0, 4_999_999.0):
            a_star, nev, flo, fhi = bisect_root(cell, b)
            if a_star is None:
                # a >= 0 内无零点：说明 a+20b 的零点 < 20b，该 b 下需要 a < 0（不合法）
                print("      b=%15.4f -> a>=0 内无零点（f(0)=%+.6e > 0；零点要求 a+20b < 20b=%s）"
                      % (b, flo, 20.0 * b))
                numeric[cell].append({"b": b, "a_root": None,
                                      "a_plus_20b": None, "note": "root outside a>=0",
                                      "f_at_a0": flo})
                continue
            apb = a_star + 20.0 * b
            enet = float(expected_net(cell, a_star, b))
            numeric[cell].append({"b": b, "a_root": a_star, "a_plus_20b": apb,
                                  "E_net_at_root": enet, "evals": nev})
            print("      b=%15.4f -> a*=%18.6f ; a*+20b = %18.6f ; E[net](a*,b) = %+.3e"
                  % (b, a_star, apb, enet))
    out["numeric_roots"] = numeric

    # --- 5) 线性性检验：a+20b 相同但 (a,b) 分解不同 -> E[net] 是否相同 ---
    print("\n[5] 线性性直接检验：固定 a+20b，改变 (a,b) 分解")
    lin = {}
    for cell in ("A", "B", "C", "D"):
        target = float(analytic[cell])
        vals = []
        for a in (0.0, 2_500_000.0, 5_000_000.0, 7_500_000.0, 10_000_000.0):
            b = (target - a) / 20.0
            if b < -1e-6:                        # b 必须 >= 0
                continue
            vals.append((b, a, float(expected_net(cell, a, b))))
        if not vals:
            print("    %s: 该 a+20b 取值下无合法 (a<=1e7, b>=0) 分解" % cell)
            lin[cell] = {"points": [], "spread": None}
            continue
        spread = max(v[2] for v in vals) - min(v[2] for v in vals)
        lin[cell] = {"points": vals, "spread": spread}
        print("    %s: 在同一条 a+20b=%-.6f 上取 %d 个分解点，E[net] 极差 = %.3e"
              % (cell, target, len(vals), spread))
        for b, a, e in vals:
            print("        (a=%.4f, b=%.4f) -> E[net]=%+.6e" % (a, b, e))
    out["linearity"] = {c: {"spread": v["spread"], "n_points": len(v["points"])} for c, v in lin.items()}

    # 二阶差分检验（对 a+20b 沿一条 b 固定的直线扫描）
    print("\n[5b] 二阶差分检验（固定 b=0，a 等距扫描，步长 1e6）")
    d2 = {}
    for cell in ("A", "B", "C", "D"):
        xs = [float(analytic[cell]) - 3e6 + i * 1e6 for i in range(7)]
        ys = [float(expected_net(cell, x, 0.0)) for x in xs]
        second = [ys[i + 2] - 2 * ys[i + 1] + ys[i] for i in range(len(ys) - 2)]
        d2[cell] = second
        print("    %s: 二阶差分 = %s （|max| = %.3e）" % (cell, ["%.2e" % s for s in second], max(abs(s) for s in second)))
    out["second_difference"] = {c: v for c, v in d2.items()}

    # --- 6) 零点处 E[net] 是否 ≈ 0 ---
    print("\n[6] 零点处 E[net] 残差（数值根 vs 解析根）")
    resid = {}
    for cell in ("A", "B", "C", "D"):
        roots = [r["a_plus_20b"] for r in numeric[cell] if r.get("a_plus_20b") is not None]
        mean_root = sum(roots) / len(roots)
        e_at_num = float(expected_net(cell, mean_root, 0.0))
        e_at_ana = float(expected_net(cell, float(analytic[cell]), 0.0))
        resid[cell] = {"numeric_root_spread": max(roots) - min(roots),
                       "mean_numeric_root": mean_root,
                       "E_net_at_mean_numeric_root": e_at_num,
                       "E_net_at_analytic_root": e_at_ana}
        print("    %s: 数值根极差 %.3e ; 平均值 %.6f ; E[net]@数值根 = %+.3e ; 解析根 = %.6f, E[net]=%+.3e"
              % (cell, max(roots) - min(roots), mean_root, e_at_num,
                 float(analytic[cell]), e_at_ana))
    out["residual"] = resid

    # --- 7) 与报告值对比 ---
    print("\n[7] 独立结果 vs 被检验结论")
    cmp_rows = []
    all_agree = True
    for cell in ("A", "B", "C", "D"):
        mine = Decimal(analytic[cell].numerator) / Decimal(analytic[cell].denominator)
        claimed = CLAIMED[cell]
        diff = mine - claimed
        rel = float(diff / claimed) if claimed else float("nan")
        numeric_mean = Decimal(str(resid[cell]["mean_numeric_root"]))
        ndiff = numeric_mean - claimed
        ok = abs(float(diff)) < 1e-6
        all_agree &= ok
        cmp_rows.append({"cell": cell, "claimed": str(claimed), "analytic": str(mine),
                         "numeric": str(numeric_mean), "diff_analytic": str(diff),
                         "diff_numeric": str(ndiff), "rel_diff": rel, "agree": ok})
        print("    %s: 报告 %18s | 解析 %18s | 数值 %18s | 差(解析) %+.6e | rel %.2e | %s"
              % (cell, claimed, mine, numeric_mean, float(diff), rel, "一致" if ok else "**不一致**"))
    out["comparison"] = cmp_rows
    out["all_agree"] = all_agree

    # --- 8) 全域课税状态检查：a+20b ∈ [0, 1.1e8] 内是否始终只有 k=4,5 课税 ---
    print("\n[8] 全域课税状态（a+20b 从 0 扫到 1.1e8）")
    tax_scan = {}
    for cell in ("A", "B", "C", "D"):
        taxed_sets = set()
        for i in range(0, 111):
            apb = i * 1e6
            flags = tuple(tax(R(cell, k, apb, 0.0)) > 0 for k in range(6))
            taxed_sets.add(flags)
        tax_scan[cell] = [list(f) for f in taxed_sets]
        print("    %s: 扫描中出现的课税向量集合 = %s" % (cell, [list(f) for f in taxed_sets]))
    out["tax_scan"] = tax_scan

    with open(os.path.join(HERE, "lens2_independent_result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\n[write] %s" % os.path.join(HERE, "lens2_independent_result.json"))
    return out


if __name__ == "__main__":
    main()
