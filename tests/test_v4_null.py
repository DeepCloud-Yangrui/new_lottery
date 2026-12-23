import numpy as np
import pytest

from tools.v4_null import (
    draw_null,
    statistics,
    compare_null,
    holm,
    single_strategy_reference,
    validate_history,
)


def test_null_draws():
    a = draw_null(64, 1, stream=1)
    assert a.shape == (64, 7)
    assert np.array_equal(a, draw_null(64, 1, stream=1))
    assert not np.array_equal(a, draw_null(64, 2, stream=1))
    for part, limit in [(a[:, :5], 35), (a[:, 5:], 12)]:
        assert part.min() >= 1 and part.max() <= limit
        assert (np.diff(part, axis=1) > 0).all()


def test_constant_draws():
    a = np.tile(np.arange(1, 6), (300, 1))
    assert np.allclose(statistics(a), [6 / 7, 1 - 10 / 595, 5 - 5 / 7])
    for ids in [[1, 1], [2, 1], [1, 3]]:
        with pytest.raises(ValueError):
            validate_history(np.array(ids), draw_null(2, 1, stream=0))
    for bad in [0, 1, 36]:
        a[0, 1] = bad
        with pytest.raises(ValueError):
            statistics(a)
    assert np.allclose(holm([0.01, 0.03, 0.04]), [0.03, 0.06, 0.06])
    assert compare_null(np.ones(3), np.ones((4, 3)))["b"] == [4, 4, 4]


def test_reference():
    import itertools
    from collections import Counter

    counts = Counter(
        len({1, 2, 3, 4, 5}.intersection(x)) for x in itertools.combinations(range(1, 36), 5)
    )
    ref = single_strategy_reference()
    assert [counts[i] for i in range(6)] == ref["counts"]
    assert sum(ref["counts"]) == 324632 and ref["counts"][5] == 1
    assert ref["mean"] == pytest.approx(5 / 7)
    assert ref["brier"] == pytest.approx(6 / 49)
    assert single_strategy_reference(threshold=0)["tail"] == 1
    assert single_strategy_reference(threshold=801)["tail"] == 0
