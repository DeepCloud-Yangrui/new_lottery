import pytest
import numpy as np
from scipy.stats import binom

from tools.v5_power import exact_power, common, design
from tools.v5_baseline import summarize


@pytest.mark.parametrize("d", [.1, -.1])
def test_discrete_cutoffs(d):
    assert exact_power(5, .5, d) == dict(k=None, power=0.)
    assert exact_power(6, .5, d)["k"] == (6 if d > 0 else 0)
    assert exact_power(6, .5, d)["power"] == pytest.approx(.6**6)


def test_vector_tail():
    for p in [1/7, 2/119]:
        for d in [-.01, .01]:
            for n in [1, 60, 451, 20000]:
                prob = binom.pmf(np.arange(n+1), n, p)
                mask = (prob.cumsum() if d < 0 else prob[::-1].cumsum()[::-1]) <= .025
                expected = binom.pmf(np.arange(n+1), n, p+d)[mask].sum()
                assert exact_power(n, p, d)["power"] == pytest.approx(expected, abs=1e-10)


def test_power_gate():
    assert common([.7999, .8], [.9, .8]) == 2
    assert common([.8, .7999], [.79, .81]) is None


def test_fixed_identity():
    base = summarize([(7001+i, f"2007-05-3{i}", (1,2,3,4,5), (1,2)) for i in range(2)])
    for key, value in [("ids", [2]), ("sign", -1)]:
        targets = dict(base["targets"])
        targets["S"] = dict(targets["S"], **{key: value})
        with pytest.raises(ValueError):
            design(targets, frozen=base["targets"])
