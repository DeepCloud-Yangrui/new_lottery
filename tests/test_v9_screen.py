import numpy as np
import pytest
from tools.v9_screen import inference, clusters


def test_gate():
    ic = np.zeros((800, 32))
    ic[:, 0] = 0.03
    ic[:200, 1] = 0.1
    ic[:, 7] = 0.03
    r = inference(ic, np.zeros((9999, 2, 32)))
    assert [x["id"] for x in r if x["passed"]] == ["F001"]
    assert r[7]["p"] == 1 and not r[1]["stable"]
    with pytest.raises(ValueError):
        inference(ic, np.zeros((1, 2, 32)))


def test_clusters():
    c = np.array([[1, 0.94, 0, 0], [0.94, 1, -0.92, 0], [0, -0.92, 1, 0], [0, 0, 0, 1]])
    assert clusters(c) == {0: 1, 1: 1, 2: 1, 3: 4}


def test_unobserved_jackpot():
    from tools.v9_screen import quotes

    def settle(k):
        if k == 5:
            raise ValueError("21034 missing paid amount for prize")
        return {"net": 5}

    assert quotes(settle, {1, 4})[5] is None
    with pytest.raises(ValueError):
        quotes(settle, {5})
