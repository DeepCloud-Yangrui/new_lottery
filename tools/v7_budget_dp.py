"""Exact probability mass propagation. Cash values are integer cents."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import prod

from tools.v7_states import COST, DEN, WEIGHTS, check_floor


def permitted(cash, cap_cents=50000):
    return COST - cash <= cap_cents


def account_distribution(schedule, cap_cents=50000):
    """One continuing account. Absorb failures immediately after settlement;
    they count as stops only when a subsequent opportunity exists.
    """
    horizon = len(schedule)
    if not horizon or cap_cents < COST:
        raise ValueError("Initially unfunded or empty")
    for amounts in schedule:
        check_floor(amounts, horizon)
    live = {(0, False): 1}
    safe = 0
    frozen = Counter()
    scale = 1
    risk = []
    mean = F(0)
    median = 0
    prior_stopped = F(0)
    for t, amounts in enumerate(schedule, 1):
        stopped = F(frozen["total"], scale)
        reach = 1 - stopped
        mean += reach
        median += int(reach > F(1, 2))
        scale *= DEN
        safe *= DEN
        for key in frozen:
            frozen[key] *= DEN
        max_future_cost = (horizon - t) * COST
        following = defaultdict(int)
        low = Counter()
        for value, weight in zip(amounts[:4], WEIGHTS[:4], strict=True):
            low[value - COST] += weight
        high = sum(WEIGHTS[4:])
        for (cash, ever), mass in live.items():
            safe += mass * high
            for delta, w in low.items():
                after = cash + delta
                if after > max_future_cost:
                    safe += mass * w
                else:
                    following[after, ever or after > 0] += mass * w
        live = {}
        counts = Counter()
        for (cash, ever), mass in following.items():
            if cash < -cap_cents:
                raise ArithmeticError("Budget violated")
            if permitted(cash, cap_cents):
                live[cash, ever] = mass
                target = counts
            else:
                target = frozen
                target["total"] += mass
            if cash > 0:
                target["profit"] += mass
            elif cash == 0:
                target["tie"] += mass
            else:
                target["loss"] += mass
                if ever:
                    target["ever_loss"] += mass
            if ever:
                target["ever"] += mass
            if cash <= -30000:
                target["loss300"] += mass
            if cash <= -40000:
                target["loss400"] += mass
            if cash == -cap_cents:
                target["touch"] += mass
        counts.update(frozen)
        counts["profit"] += safe
        counts["ever"] += safe
        if (
            safe + sum(live.values()) + frozen["total"] != scale
            or counts["profit"] + counts["tie"] + counts["loss"] != scale
            or frozen["total"] != frozen["loss"]
        ):
            raise ArithmeticError("Probability mass lost")
        row = {
            key: F(counts[key], scale)
            for key in (
                "profit",
                "tie",
                "loss",
                "ever",
                "ever_loss",
                "loss300",
                "loss400",
                "touch",
                "over",
            )
        }
        row.update(
            t=t,
            reach=reach,
            stopped=stopped,
            first_stop=stopped - prior_stopped,
            cannot_next=F(frozen["total"], scale),
            mean_plays=mean,
            median_plays=median,
        )
        risk.append(row)
        prior_stopped = stopped
    return dict(risk=risk)


def enumerate_short(schedule, cap_cents=50000):
    """No compression, including all outcome continuations of stopped paths."""
    n = len(schedule)
    if not 1 <= n <= 4:
        raise ValueError("Short windows only")
    totals = Counter()
    plays = Counter()
    for events in product(range(6), repeat=n):
        weight = prod(WEIGHTS[k] for k in events)
        cash = peak = minimum = used = 0
        for table, k in zip(schedule, events):
            if cash + cap_cents < COST:
                break
            cash += table[k] - COST
            peak = max(peak, cash)
            minimum = min(minimum, cash)
            used += 1
        plays[used] += weight
        flags = dict(
            profit=cash > 0,
            tie=cash == 0,
            loss=cash < 0,
            ever=peak > 0,
            ever_loss=peak > 0 > cash,
            loss300=cash <= -30000,
            loss400=cash <= -40000,
            touch=minimum == -cap_cents,
            over=minimum < -cap_cents,
            reach=used == n,
            stopped=used < n,
            first_stop=used == n - 1,
            cannot_next=cash + cap_cents < COST,
            mean_plays=used,
        )
        for key, value in flags.items():
            totals[key] += value * weight
    result = {k: F(v, DEN**n) for k, v in totals.items()}
    result.update(
        t=n,
        median_plays=next(
            i for i in range(n + 1) if 2 * sum(plays[j] for j in range(i + 1)) >= DEN**n
        ),
    )
    return result
