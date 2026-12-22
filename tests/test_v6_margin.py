from decimal import Decimal as D

import pytest

from tools import profit_accounting as pa
from tools.v6_margin import synthetic, settlement_grid, summary, sensitivity


def grid(active=True):
    snap, levels = synthetic()
    return settlement_grid(26050, snap, levels if active else set(), pa.TAX_2024_MERGED)


def test_margin_identity():
    rows = grid()
    assert sum(r["weight"] for r in rows) == 324632
    assert [r["weight"] for r in rows][-3:] == [4350, 150, 1]
    assert rows[3]["gross"] == 1125
    assert rows[5]["floating"] == 1234567 + 20 * 234567
    assert rows[5]["fixed"] == 45 * 5000
    assert summary(rows)["break_even"] == D("28329830")
    gains = sensitivity(rows)
    assert gains["一等奖"] * 324632 == pytest.approx(0.8)
    assert gains["二等奖"] * 324632 == pytest.approx(16.0)


def test_half_yuan_and_tax():
    assert pa.exact_tax(D(10000), pa.TAX_2024_MERGED) == 0
    assert pa.exact_tax(D("10000.5"), pa.TAX_2024_MERGED) == D("2000.1")
    assert grid()[2]["bonus"] == D("107.5")
    assert grid(False)[3]["gross"] == 675


def test_no_fallback():
    snap, levels = synthetic()
    with pytest.raises(ValueError):
        settlement_grid(26050, None, levels, pa.TAX_2024_MERGED)
    snap.exact_amounts[26050, "一等奖"] = None
    snap.levels[26050, "一等奖"] = (0, 0)
    rows = settlement_grid(26050, snap, levels, pa.TAX_2024_MERGED)
    assert rows[5]["gross"] is None and summary(rows)["profit"] is None
    assert summary(rows)["break_even"] == D("28329830")
    snap.exact_amounts[26050, "六等奖"] = None
    with pytest.raises(ValueError):
        settlement_grid(26050, snap, levels, pa.TAX_2024_MERGED)
