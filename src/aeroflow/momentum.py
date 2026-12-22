"""One oriented dual-volume stencil. Transpose and exchange u,v for y."""

import numpy as np


def component(q, w, h, k, nu, periodic, transverse_periodic, outlet, transverse_outlet, low, high):
    """q is the normal face velocity. w transports q across transverse faces.

    q spans the normal endpoints; w spans the transverse endpoints.
    Exterior normal faces are frozen except for an open half volume downstream.
    """
    left = np.r_[h[-1], h]
    right = np.r_[h, h[0]]
    width = (left + right) / 2
    qm = np.roll(q, 1, axis=1)
    qp = np.roll(q, -1, axis=1)
    qm[:, 0] = q[:, -2]
    qp[:, -1] = q[:, 1]
    if outlet:
        width[-1] = h[-1] / 2
        qp[:, -1] = q[:, -1]
    diffusion = ((qp - q) / right - (q - qm) / left) / width
    convection = (((qp + q) / 2) ** 2 - ((q + qm) / 2) ** 2) / width
    # Cross-flow through the two half cells making up each side.
    wk = w * h
    cross = np.concatenate([wk[:, -1:], wk], axis=1) + np.concatenate([wk, wk[:, :1]], axis=1)
    cross /= left + right
    if outlet:
        cross[:, -1] = w[:, -1]
    g = np.empty((len(k) + 2, len(h) + 1))
    g[1:-1] = q
    distances = np.r_[k[0], (k[1:] + k[:-1]) / 2, k[-1]]
    if transverse_periodic:
        g[0] = q[-1]
        g[-1] = q[0]
        distances[[0, -1]] = (k[0] + k[-1]) / 2
    else:
        g[0] = 2 * low - q[0]
        g[-1] = q[-1] if transverse_outlet else 2 * high - q[-1]
    diffusion += np.diff(np.diff(g, axis=0) / distances[:, None], axis=0) / k[:, None]
    convection += np.diff(cross * ((g[1:] + g[:-1]) / 2), axis=0) / k[:, None]
    rhs = nu * diffusion - convection
    if not periodic:
        rhs[:, 0] = 0
        if not outlet:
            rhs[:, -1] = 0
    return rhs
