from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod

import pytest

from tools.v5_pairs import pair_weights, pair_summary


def test_two_draws():
    assert pair_weights(2, 1, 1) == {0:75, 1:58}
    assert pair_summary(2, 1, 1, 1)["mean"] == Fraction(58,133)


@pytest.mark.parametrize("n", range(2,6))
def test_exhaustive(n):
    counts = Counter()
    for draws in product(range(4), repeat=n):
        a = sum(x in (0,1) for x in draws)
        b = sum(x in (0,2) for x in draws)
        counts[a,b,draws.count(0)] += prod([2,15,15,87][x] for x in draws)
    for a,b in product(range(n+1), repeat=2):
        weights = pair_weights(n,a,b)
        total = sum(counts[a,b,x] for x in range(n+1))
        for x,w in weights.items():
            assert Fraction(w, sum(weights.values())) == Fraction(counts[a,b,x], total)
            assert pair_summary(n,a,b,x) == pair_summary(n,b,a,x)
            assert sum(counts[a,b,y] for y in range(n+1) if y < pair_summary(n,a,b,x)["lo"]) * 40 <= total


def test_degenerate_and_invalid():
    assert pair_summary(4,0,4,0)["p"] == 1
    assert pair_summary(4,4,4,4)["lo"] == 4
    with pytest.raises(ValueError):
        pair_summary(4,4,3,2)
