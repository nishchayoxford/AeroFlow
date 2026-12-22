"""Projected two-stage Runge–Kutta in NumPy. No pressure under-relaxation."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .momentum import component
from .projection import Projection


def mid(x):
    return (x[1:] + x[:-1]) / 2


@dataclass
class Problem:
    name: str
    x: np.ndarray
    y: np.ndarray
    nu: float
    dt: float
    steps: int
    u: np.ndarray
    v: np.ndarray
    force: float = 0.0
    U: float = 0.0
    V: float = 0.0
    eta: float = 1.0
    stride: int = 0

    def __post_init__(self):
        self.P = Projection(self.x, self.y, self.name)
        self.dx, self.dy = self.P.dx, self.P.dy
        self.mu = np.zeros_like(self.u)
        self.mv = np.zeros_like(self.v)
        if not self.stride:
            self.stride = self.steps


def rhs(c, u, v):
    a = component(
        u,
        v,
        c.dx,
        c.dy,
        c.nu,
        c.P.px,
        c.P.py,
        c.P.open,
        False,
        c.U,
        1.0 if c.name == "cavity" else c.U,
    )
    b = component(v.T, u.T, c.dy, c.dx, c.nu, c.P.py, c.P.px, False, c.P.open, c.V, c.V).T
    return a + c.force - c.mu * u / c.eta, b - c.mv * v / c.eta


def simulate(c):
    u, v = c.u.copy(), c.v.copy()
    history = []
    t0 = perf_counter()
    pressure_time = 0.0
    for n in range(1, c.steps + 1):
        a, b = u, v
        for _ in range(2):
            f, g = rhs(c, a, b)
            us, vs = a + c.dt * f, b + c.dt * g
            start = perf_counter()
            a, b, p = c.P.project(us, vs, c.dt)
            pressure_time += perf_counter() - start
        u, v = (u + a) / 2, (v + b) / 2
        if c.name == "foil" and c.stride > 0 and n % c.stride == 0:
            from .foil import sample

            history.append(sample(c, n, u, v))
    return dict(
        u=u,
        v=v,
        p=p,
        us=us,
        vs=vs,
        seconds=perf_counter() - t0,
        pressure_seconds=pressure_time,
        history=np.asarray(history),
    )
