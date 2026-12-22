from fractions import Fraction as F

import pytest

from tools.v7_states import COST, DEN, WEIGHTS
from tools.v7_budget_dp import account_distribution, permitted, enumerate_short

PAY = (500, 500, 11500, 67500, 1420000, 18000000)
P = F(WEIGHTS[0] + WEIGHTS[1], DEN)


def constant(value):
    return (value,) * 4 + PAY[4:]


def test_stop_before_fourth():
    result = account_distribution([PAY] * 4)
    rows = result["risk"]
    assert rows[2]["stopped"] == 0 and rows[2]["cannot_next"] == P**3
    assert rows[3]["first_stop"] == rows[3]["stopped"] == P**3
    assert rows[3]["reach"] == 1 - P**3
    assert rows[3]["loss300"] >= P**3
    assert rows[3]["mean_plays"] == 4 - P**3


def test_exact_boundary():
    assert permitted(-36800)
    assert not permitted(-36801)
    r = account_distribution([constant(2800), constant(0), constant(0), constant(0)])["risk"]
    assert r[3]["touch"] == F(sum(WEIGHTS[:4]), DEN) ** 4
    assert r[3]["over"] == 0


def test_positive_then_loss():
    r = account_distribution([constant(13500), constant(0)])["risk"][-1]
    assert r["ever"] == 1
    assert r["ever_loss"] == F(sum(WEIGHTS[:4]), DEN) ** 2
    assert r["loss"] == r["ever_loss"]


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_mass_conservation(n):
    schedule = [PAY, constant(13200), constant(20), PAY][:n]
    row = account_distribution(schedule)["risk"][-1]
    assert row["profit"] + row["tie"] + row["loss"] == 1
    assert row == enumerate_short(schedule)
    assert account_distribution([PAY] * n)["risk"][-1] == enumerate_short([PAY] * n)


def test_safe_paths_keep_participating():
    r = account_distribution([constant(0)] * 9)["risk"][-1]
    assert r["reach"] == 1 - F(sum(WEIGHTS[:4]), DEN) ** 3
    assert r["profit"] == r["reach"]
    assert r["median_plays"] == 3
    assert r["mean_plays"] == 3 + 6 * r["reach"]


def test_reject_bad_horizon():
    with pytest.raises(ValueError):
        account_distribution([PAY] * 108)
