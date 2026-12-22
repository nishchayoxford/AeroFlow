"""Re-space the public 2-D C-grid, reflect the lower half and close the wake cut."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from aeroflow.geometry import thickness

from .data import fetch

# surface intervals per side, wall-normal intervals, wake intervals, cut indices
LEVELS = {
    "coarse": (96, 64, 54, 15, 52),
    "medium": (160, 90, 90, 15, 52),
    "fine": (240, 128, 135, 15, 52),
    "far": (160, 97, 98, 12, 56),
}


def cgrid(level):
    n, m, w, start, stop = LEVELS[level]
    raw = np.fromstring(fetch("grid"), sep=" ")
    if tuple(raw[:3]) != (1, 225, 65):
        raise ValueError("unexpected PLOT3D topology")
    base = raw[3:].reshape(2, 65, 225).transpose(1, 2, 0)[:, :113].copy()
    base[:, :, 1] -= base[:, 112:, 1]
    # Arc length blended with original clustering: resolve both nose and midchord.
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base[0, 48:], axis=0), axis=1))]
    weights = 0.76 * arc / arc[-1] + 0.24 * np.linspace(0, 1, 65)
    body = PchipInterpolator(weights, np.arange(48, 113))(np.linspace(0, 1, n + 1))
    xi = np.r_[np.linspace(start, 48, w, endpoint=False), body]
    # Preserve near-field rows on the extended domain.
    zeta = np.linspace(0, 52, 91 if level == "far" else m + 1)
    if level == "far":
        zeta = np.r_[zeta, np.linspace(52, stop, 8)[1:]]
    half = CubicSpline(np.arange(113), base, axis=1)(xi)
    half = CubicSpline(np.arange(65), half)(zeta)
    half[:, -1, 1] = 0.0
    half[0, -1, 0] = 0.0
    half[0, w, 0] = 1.0
    wall = half[0].copy()
    wall[:w, 1] = 0
    wall[w:, 1] = -thickness(wall[w:, 0])
    half += wall - half[0]
    half[0] = wall
    # Increase local radial distances where stretching would create slivers.
    edge = np.linalg.norm(np.diff(wall, axis=0), axis=1)
    ds = np.maximum(np.r_[edge, 0], np.r_[0, edge])
    first = np.linalg.norm(half[1] - wall, axis=1)
    # Bound anisotropy by redistributing arclength *along* each existing line.
    # Keep the exterior endpoints fixed; enforce growth even far down the wake.
    delta = np.maximum(0, np.maximum(ds / 52.0, 0.00038) - first)
    delta[:w] = np.maximum(delta[:w], ds[:w] / np.minimum(45, 28 + 2 * np.arange(w)))
    j = np.arange(m + 1)
    for i in range(len(xi)):
        q = half[:, i].copy()
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        loc = s + (1 - s / s[-1]) * delta[i] * j
        if np.any(np.diff(loc) <= 0.0):
            raise ValueError("non-monotonic radial distribution")
        half[:, i] = CubicSpline(s, q)(loc)
    # Bisect the last few highly stretched exterior layers.
    tail = 7 if level == "far" else 3
    r = m - tail
    half = np.concatenate((half[:r], CubicSpline(j, half)(np.linspace(r, m, 2 * tail + 1))))
    return np.concatenate((half, half[:, -2::-1] * [1.0, -1.0]), axis=1), w
