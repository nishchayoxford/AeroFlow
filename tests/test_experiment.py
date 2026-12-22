import numpy as np


def test_ladson():
    from engineering.data import experiments

    a = experiments()
    assert a.shape == (18, 3) and np.all(np.diff(a[:, 0]) > 0)
    np.testing.assert_equal(a[a[:, 0] == 10.10], [[10.10, 1.0775, 0.01175]])
    np.testing.assert_equal(a[a[:, 0] == 4.11], [[4.11, 0.4397, 0.00879]])
    assert a[-2, 1] < a[-3, 1] and a[-2, 2] > 0.2
