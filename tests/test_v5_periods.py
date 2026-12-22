import numpy as np
import pytest

from tools.v5_periods import block_summary, adjust_family


def test_equal_blocks():
    events = np.array([0,1,1,0,1,1,0,0])
    rows = block_summary(events)
    assert [r["count"] for r in rows] == [1,1,2,0]
    assert sum(r["size"] for r in rows) == len(events)
    assert sum(r["count"] for r in rows) == events.sum()
    with pytest.raises(ValueError):
        block_summary(events[:-1])


def test_exact_tail():
    assert block_summary(np.array([0,0,1,1]), 2)[0]["p"] == pytest.approx(1/3)


def test_family_size():
    pairs = [dict(key=f"{i}-{j}", p=.01) for i in range(1,36) for j in range(i+1,36)]
    blocks = [dict(key=f"{t}{i}", p=.5) for t in "SP" for i in range(1,5)]
    pairs[0]["p"] = .00001
    assert adjust_family(pairs,blocks)[0]["holm"] == pytest.approx(.00603)
    for bad in [pairs[:-1], pairs[:-1]+pairs[:1]]:
        with pytest.raises(ValueError):
            adjust_family(bad,blocks)
    with pytest.raises(ValueError):
        adjust_family(pairs,blocks[:-1])
