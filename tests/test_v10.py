import numpy as np
import pytest
from tools.v10_replay import generate, stat, decision, forecast
from tools.v10_boundary import limit, stress


def test_null():
    a = generate(1)
    assert a.shape == (2860, 7)
    assert np.array_equal(generate(1), a)
    assert not np.array_equal(generate(1, True), a)
    for v, n in [(a[:, :5], 35), (a[:, 5:], 12)]:
        assert np.all(np.diff(v) > 0) and v.min() == 1 and v.max() == n


def test_family():
    assert stat([19, 13, 12, 11, 17]) == (8, 3)
    assert stat([5, 3, 3, 6, 5]) == (2, 1)
    assert stat([1, 3, 5, 6, 4]) == (-2, 1)
    with pytest.raises(ValueError):
        stat([1, 2])


def test_cutoff():
    assert decision([8] * 3 + [0] * 196, 3, 2)["advance"]
    assert not decision([8] * 4 + [0] * 195, 3, 2)["advance"]
    assert not decision([0] * 199, 2, 3)["advance"]
    with pytest.raises(ValueError):
        decision([1] * 198, 4, 3)


def test_seconds():
    assert forecast([100, 120, 110], 199, 30000)
    assert not forecast([100, 240, 110], 199, 50000)


def test_limit():
    assert limit([-127, -127, -127, 543]) == (3, -381)
    assert limit([-127, -127, -114, -132]) == (4, -500)


def test_conversion():
    r = stress([0] * 670 + [2] * 111 + [3] * 19, [1400, 1400, 30700, 147000, 0, 0])
    assert (r["gap"], r["to2"], r["to3"]) == (34213, 117, 24)
    assert stress([0] * 800, [500, 500, 11500, 67500, 0, 0])["to2"] is None


def test_checkpoint():
    from tools.run_v10_audit import check_point

    row = dict(
        index=2,
        trial=False,
        seconds=10,
        counts=[4] * 5,
        T=0,
        winner=1,
        details=[dict(ensemble=[[1, 0.1]] * 4) for _ in range(5)],
    )
    check_point(row, 2, False)
    for change in [dict(index=1), dict(trial=True), dict(T=8), dict(counts=[4, 4, 4, 4, 3])]:
        with pytest.raises(ValueError):
            check_point(dict(row, **change), 2, False)


def test_dated_synthetic():
    from tools.v4_replay import make_dataset
    from tools.v9_ablation import mask

    cfg = {"features": {"windows": [10, 30, 100], "min_history": 120}}
    a = generate(11)[:125]
    b = a.copy()
    b[-2:] = generate(12)[:2]
    x, y = [make_dataset(np.arange(125), v, cfg) for v in [a, b]]
    assert np.array_equal(x["X"][:-1], y["X"][:-1])
    assert not np.array_equal(x["y"][-2:], y["y"][-2:])
    assert np.array_equal(sum(x["X"] - mask(x["X"], i) for i in range(1, 5)), x["X"])
