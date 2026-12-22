from decimal import Decimal

import pytest

from tools.v7_states import WEIGHTS, cents, check_floor, verify_row, protocol, inputs
from tools.v6_margin import BACK


def test_weights():
    assert sum(WEIGHTS) == 324632
    assert WEIGHTS[3:] == (4350, 150, 1)
    assert BACK == ((2, 1), (1, 20), (0, 45))
    assert cents(Decimal("7.5")) == 750
    with pytest.raises(ValueError):
        cents(Decimal("0.001"))


def test_fixed_floor():
    assert check_floor([0, 0, 0, 100, 1420000, 18000000], 103) == 60400


@pytest.mark.parametrize("high", [0, 396000, 395999])
def test_invalid_horizon(high):
    with pytest.raises(ValueError):
        check_floor([0, 0, 0, 100, high, 18000000], 30)


def test_row_mismatch():
    row = dict(issue=26014, k=0, net=Decimal("5"), missing="")
    verify_row(row, dict(issue="26014", k="0", net="5.0", missing=""))
    with pytest.raises(ValueError):
        verify_row(row, dict(issue="26014", k="0", net="", missing=""))


def test_missing_snapshot(tmp_path):
    cfg = protocol()
    cfg["inputs"] = {str(tmp_path / "missing.csv"): "0" * 64}
    with pytest.raises((ValueError, FileNotFoundError)):
        inputs(cfg)
