import numpy as np
import pytest


@pytest.mark.parametrize("case", ["vortex", "channel", "cavity", "foil"])
def test_projection(case):
    from aeroflow.projection import Projection

    x, y = np.linspace(0, 1, 15) ** 1.3, np.linspace(0, 2, 11) ** 1.2
    P = Projection(x, y, case)
    rng = np.random.default_rng(42)
    u, v = rng.normal(size=(10, 15)), rng.normal(size=(11, 14))
    u[:, 0] = u[:, -1] if case in ("channel", "vortex") else 0
    if case == "cavity":
        u[:, -1] = 0
    if case == "vortex":
        v[0] = v[-1]
    else:
        v[0] = v[-1] = 0
    a, b, p = P.project(u, v, 0.031)
    divergence = np.diff(a) / np.diff(x) + np.diff(b, axis=0) / np.diff(y)[:, None]
    assert np.max(abs(divergence)) < 2e-10
    residual = (P.matrix @ p.ravel()).reshape(p.shape) + P.div(u, v) / 0.031
    np.testing.assert_allclose(divergence, 0.031 * residual, atol=2e-12)
    if case == "foil":
        np.testing.assert_allclose(a[:, -1], u[:, -1] + 0.062 * p[:, -1] / np.diff(x)[-1])
    else:
        assert abs(np.diff(y) @ p @ np.diff(x)) < 1e-10
