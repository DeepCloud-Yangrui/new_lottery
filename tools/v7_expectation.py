"""Unconditional cash expectations, retaining all high-payout exposure."""

from fractions import Fraction as F

from tools.v7_states import WEIGHTS, DEN, COST


def conditional_net(amounts):
    gross = sum(a * w for a, w in zip(amounts, WEIGHTS, strict=True))
    return F(gross - DEN * COST, 100 * DEN)


def expected_cash(reach, conditional_net):
    q = list(map(F, reach))
    if any(not 0 <= p <= 1 for p in q) or any(a < b for a, b in zip(q, q[1:])):
        raise ValueError("Invalid participation curve")
    plays = sum(q, F(0))
    cost = plays * F(COST, 100)
    profit = sum((p * F(net) for p, net in zip(q, conditional_net, strict=True)), F(0))
    return dict(
        plays=plays,
        expected_cost=cost,
        expected_net_return=cost + profit,
        expected_profit=profit,
        per_play=profit / plays if plays else None,
        roi=profit / cost if cost else None,
    )


def scenarios(label, risk, net_by_type, points):
    reach = [r["reach"] for r in risk]
    result = []
    for basis, values in net_by_type.items():
        unit = [conditional_net(pay) for pay in values]
        for t in points:
            for account, prob in [("limited", reach[:t]), ("full", [1] * t)]:
                row = expected_cash(prob, unit[:t])
                if len(set(unit[:t])) == 1 and row["per_play"] != unit[0]:
                    raise ArithmeticError("Unit expectation changed")
                # Equivalent conditional mean F (a + 20b) required, fixed awards only.
                threshold = -row["per_play"] * DEN * F(5, 4) if basis == "fixed" else None
                result.append(
                    dict(
                        scenario=label,
                        t=t,
                        basis=basis,
                        account=account,
                        break_even_float=threshold,
                        **row
                    )
                )
    return result
