import numpy as np
import pytest
from tools.v9_factors import reference, ranks, ties, generate


def test_reference():
    a = generate(10, 600)
    b = reference(a, ties([1])[0])
    assert b.shape == (32, 35)
    assert np.allclose(b[0].sum(), 5)
    assert np.allclose(b[14, a[-1]], 0)
    assert np.isfinite(b).all()
    assert np.array_equal(generate(10, 600), a)
    assert np.all(np.diff(a, axis=1) > 0)


def test_zero_and_injected():
    y = np.array([[1] * 5 + [0] * 30], float)
    assert ranks(np.stack([y, y * 0, -y], axis=1), y)[0].tolist() == pytest.approx([1, 0, -1])
    with pytest.raises(ValueError):
        ranks(y[:, None], y * 0)
