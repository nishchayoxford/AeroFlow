import numpy as np
import pytest

from aeroflow.solver import simulate


def test_refinement_and_symmetry():
    from aeroflow.foil import diagnostics, foil, profile

    c = foil(n=32, alpha=0.0, end=0.05, dt=0.00125, stride=4)
    assert np.max(c.dx) > 5 * np.min(c.dx) and c.mu.sum() > 30
    s = simulate(c)
    d = diagnostics(c, s)
    assert abs(d["cl"]) < 1e-10 and d["cd"] > 0
    assert d["div_inf"] < 1e-10 and d["residual_inf"] < 2e-7 and d["net_flux"] < 1e-10
    assert s["history"].shape == (10, 6)
    cp = profile(c, s)
    np.testing.assert_allclose(cp[:, 1], cp[:, 2], atol=1e-11)


def test_stability_guard():
    from aeroflow.foil import foil

    with pytest.raises(ValueError, match="stability"):
        foil(n=48, dt=0.01)
