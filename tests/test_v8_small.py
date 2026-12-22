from fractions import Fraction as F
import pytest
from tools.v8_small import cut, edge, control, budget, describe, holm, structure
from tools.v7_budget_dp import enumerate_short

PAY = (500, 500, 11500, 67500, 0, 0)


def test_cut():
    assert cut(PAY[:4] + (1234567, 9000000)) == PAY
    with pytest.raises(ValueError):
        cut(PAY[:-1])
    with pytest.raises(ValueError):
        cut((0, 0, 1, 500000, 0, 0))


def test_line():
    r = edge(PAY)
    assert r["p2_only"] is None
    assert r["p3_only"] == pytest.approx(0.1690227)
    assert r["mean"] == pytest.approx(-104.267352)


@pytest.mark.parametrize("n", [1, 3, 4])
def test_exact(n):
    seq = [PAY] * n
    row = budget(seq)[-1]
    for k, v in enumerate_short(seq).items():
        assert row[k] == v
    assert row["profit"] < F(1, 10)


def test_control():
    assert control(PAY, 9, 0) == (-381, 0, 0)
    assert control(PAY, 35, 5)[0] == pytest.approx(3 * edge(PAY)["mean"])
    assert control(PAY, 9, 5)[1] > 0


def test_structure():
    assert structure([[1, 2, 3, 4, j] for j in (5, 6, 7)], set(range(1, 10))) == (4, 7)
    with pytest.raises(ValueError):
        structure([[1, 2, 3, 4, 5]] * 3, set(range(1, 10)))


def test_stats():
    r = describe([-127, -127, 10, -17], 132)
    assert r["dd"] == 261 and r["streak"] == 2
    assert holm([0.06, 0.01, 0.02]) == pytest.approx([0.06, 0.03, 0.04])
