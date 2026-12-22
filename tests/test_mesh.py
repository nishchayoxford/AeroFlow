import numpy as np


def test_shape():
    from aeroflow.geometry import thickness

    assert thickness(0.0) == thickness(1.0) == 0
    assert 0.0593 < thickness(0.3) < 0.0596


def test_cgrid():
    from engineering.data import ROOT
    from engineering.mesh import cgrid

    if not (ROOT / "runs/inputs/n0012_225-65.p2dfmt").is_file():
        import pytest

        pytest.skip("fetch pinned mesh with python -m engineering.data")
    for level in ["coarse", "medium", "fine", "far"]:
        a, w = cgrid(level)
        np.testing.assert_array_equal(a[0, : w + 1, :], a[0, : -w - 2 : -1, :])
        di = np.diff(a, axis=1)[:-1]
        dj = np.diff(a, axis=0)[:, :-1]
        assert (di[..., 0] * dj[..., 1] - di[..., 1] * dj[..., 0] > 0).all()
        assert a[0, :, 0].min() == 0 and a[0, w, 0] == 1 and a[-1, :, 0].min() < -15
