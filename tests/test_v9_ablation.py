import numpy as np
import pytest
from tools.v9_ablation import mask, summarize


def test_masks():
    x = np.ones((2, 252))
    assert np.array_equal(sum(x - mask(x, i) for i in range(1, 5)), x)
    assert [int((mask(x, i)[0] == 0).sum()) for i in range(5)] == [0, 105, 105, 35, 7]
    with pytest.raises(ValueError):
        mask(x[:, :251], 0)


def test_lost_gained():
    k = np.tile([3, 0, 2, 3], 5)
    cash = np.zeros(20)
    r = summarize(k, cash, cash, [np.roll(k, 1), cash, cash])
    assert r["lost3"] == r["new3"] == 5
    assert r["ci"] == [0.0, 0.0]
