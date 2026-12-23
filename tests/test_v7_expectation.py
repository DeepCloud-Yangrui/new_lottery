from fractions import Fraction as F
import pytest

from tools.v7_expectation import expected_cash, conditional_net


def test_zero_policy():
    d = expected_cash([0, 0], [-100, -100])
    assert d["roi"] is None and d["expected_profit"] == 0 and d["expected_cost"] == 0


def test_constant_mean():
    d = expected_cash([1, 1, F(2, 3)], [-30] * 3)
    assert d["expected_cost"] == 352
    assert d["expected_profit"] == -80 and d["roi"] == F(-30, 132)
    assert d["per_play"] == -30
    assert conditional_net((13200,) * 6) == 0


def test_reach_weighting():
    d = expected_cash([1, F(1, 2)], [-10, -30])
    assert d["expected_profit"] == -25
    assert d["expected_cost"] == 198
    assert d["roi"] == F(-25, 198)


def test_invalid_reach():
    with pytest.raises(ValueError):
        expected_cash([1, 0, 1], [-30] * 3)
    with pytest.raises(ValueError):
        expected_cash([1, 1], [-30])
