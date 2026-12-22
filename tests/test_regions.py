import numpy as np
import pytest


def test_area_from_clipped_prisms():
    from scripts.compare import overlap

    tri = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    assert overlap(tri, (0.0, 0.5, 0.0, 1.0)) == pytest.approx(0.375)
    assert overlap(tri[::-1], (0.5, 1.0, 0.0, 1.0)) == pytest.approx(0.125)
    assert overlap(tri, (2.0, 3.0, 0.0, 1.0)) == 0


def test_constant_average_and_missing_area():
    from scripts.compare import average

    data = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    np.testing.assert_allclose(average(data, np.array([0.3, 0.7]), 1), data[0])
    with pytest.raises(ValueError):
        average(data, np.array([0.3, 0.69]), 1)
