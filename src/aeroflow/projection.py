"""Compatible MAC projection. Dense transforms of sparse 1-D operators."""

import numpy as np
from scipy import linalg, sparse


def basis(h, periodic, outlet=False):
    # Integrated negative Laplacian = incidence.T @ conductance @ incidence.
    n = len(h)
    if n < 3 or not np.all(np.isfinite(h) & (h > 0)):
        raise ValueError("invalid axis")
    B = sparse.diags([-1.0, 1.0], [0, 1], shape=(n - 1, n), format="csr")
    d = (h[:-1] + h[1:]) / 2
    if periodic or outlet:
        row = np.zeros(n)
        row[-1] = -1
        if periodic:
            row[0] = 1
        B = sparse.vstack([B, row], format="csr")
        d = np.append(d, (h[-1] + (h[0] if periodic else 0)) / 2)
    K = B.T @ sparse.diags(1 / d) @ B
    w, Q = linalg.eigh(K.toarray(), np.diag(h), driver="gvd")
    if not outlet:
        w[0] = 0.0
    return sparse.diags(1 / h) @ K, w, np.ascontiguousarray(Q), np.ascontiguousarray(Q.T * h)


class Projection:
    def __init__(self, x, y, case):
        self.dx, self.dy = np.diff(x), np.diff(y)
        self.px = case in ("vortex", "channel")
        self.py = case == "vortex"
        self.open = case == "foil"
        self.Ax, lx, self.X, self.Fx = basis(self.dx, self.px, self.open)
        self.Ay, ly, self.Y, self.Fy = basis(self.dy, self.py)
        w = ly[:, None] + lx
        self.inverse = np.divide(1.0, w, where=w > 0, out=np.zeros_like(w))

    @property
    def matrix(self):
        return sparse.kronsum(self.Ax, self.Ay, format="csr")

    def div(self, u, v):
        return np.diff(u, axis=1) / self.dx + np.diff(v, axis=0) / self.dy[:, None]

    def solve(self, b):
        return self.Y @ ((self.Fy @ b @ self.Fx.T) * self.inverse) @ self.X.T

    def project(self, u, v, dt):
        p = self.solve(-self.div(u, v) / dt)
        a, b = u.copy(), v.copy()
        a[:, 1:-1] -= dt * np.diff(p, axis=1) / ((self.dx[1:] + self.dx[:-1]) / 2)
        b[1:-1] -= dt * np.diff(p, axis=0) / ((self.dy[1:] + self.dy[:-1]) / 2)[:, None]
        if self.px:
            a[:, 0] -= dt * (p[:, 0] - p[:, -1]) / ((self.dx[0] + self.dx[-1]) / 2)
            a[:, -1] = a[:, 0]
        if self.py:
            b[0] -= dt * (p[0] - p[-1]) / ((self.dy[0] + self.dy[-1]) / 2)
            b[-1] = b[0]
        if self.open:
            a[:, -1] += 2 * dt * p[:, -1] / self.dx[-1]
        return a, b, p
