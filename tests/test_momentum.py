import numpy as np


def test_cross_and_self_fluxes():
    from aeroflow.momentum import component

    rng = np.random.default_rng(71)
    q = rng.normal(size=(8, 11))
    w = rng.normal(size=(9, 10))
    dx = np.linspace(0.1, 0.3, 10)
    dy = np.linspace(0.14, 0.21, 8)
    i, j = 3, 5
    q0 = q[j, i]
    left, r = q[j, i - 1], q[j, i + 1]
    b, t = q[j - 1, i], q[j + 1, i]
    L, R = dx[i - 1], dx[i]
    H = dy[j]
    wn = (L * w[j + 1, i - 1] + R * w[j + 1, i]) / (L + R)
    ws = (L * w[j, i - 1] + R * w[j, i]) / (L + R)
    c = ((q0 + r) ** 2 - (q0 + left) ** 2) / (2 * (L + R)) + (wn * (t + q0) - ws * (b + q0)) / (
        2 * H
    )
    d = (
        2 * ((r - q0) / R - (q0 - left) / L) / (L + R)
        + 2 * ((t - q0) / (dy[j + 1] + H) - (q0 - b) / (dy[j - 1] + H)) / H
    )
    out = component(q, w, dx, dy, 0.023, False, False, False, False, 0.0, 0.0)
    np.testing.assert_allclose(out[j, i], 0.023 * d - c, rtol=1e-13)
