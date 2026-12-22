"""Independent velocity oracles for three canonical problems."""

from pathlib import Path

import numpy as np

from .solver import Problem, mid, simulate


def vortex(x, y, t, nu):
    e = np.exp(-2 * nu * t)
    return (np.sin(x) * np.cos(mid(y)[:, None]) * e, -np.cos(mid(x)) * np.sin(y[:, None]) * e)


def problem(name, n, dt=None):
    if n % 2 or n < 8:
        raise ValueError("use even n >= 8")
    x = np.linspace(0.0, 1.0, n + 1)
    y = x.copy()
    u = np.zeros((n, n + 1))
    v = np.zeros((n + 1, n))
    force = 0.0
    if name == "vortex":
        x *= 2 * np.pi
        y *= 2 * np.pi
        nu = 0.1
        end = 1.0
        u, v = vortex(x, y, 0.0, nu)
        default = 0.01
    elif name == "channel":
        # Parabolic discrete equilibrium differs by h^2. Relax from rest.
        nu = 0.1
        force = 8 * nu
        end = 12.0
        default = 0.002
    elif name == "cavity":
        nu = 0.01
        end = 16.0
        default = 0.008
    else:
        raise ValueError(name)
    step = dt or min(default, 0.22 / (nu * n * n))
    steps = int(np.ceil(end / step))
    return Problem(name, x, y, nu, end / steps, steps, u, v, force)


def measure(name, n, backend=simulate, dt=None):
    c = problem(name, n, dt)
    r = backend(c)
    u, v = r["u"], r["v"]
    if name == "vortex":
        a, b = vortex(c.x, c.y, c.steps * c.dt, c.nu)
        error = np.sqrt(np.mean((u[:, :-1] - a[:, :-1]) ** 2 + (v[:-1] - b[:-1]) ** 2))
    elif name == "channel":
        y = mid(c.y)
        error = np.max(abs(u - 4 * (y * (1 - y))[:, None]))
    else:
        yt, ut = np.loadtxt(Path(__file__).with_name("ghia.csv"), skiprows=1, delimiter=",").T
        sampled = np.interp(yt, np.r_[0.0, mid(c.y), 1.0], np.r_[0.0, u[:, n // 2], 1.0])
        error = np.max(abs(sampled - ut))
    return dict(
        case=name,
        n=n,
        error=float(error),
        div_inf=float(np.max(abs(c.P.div(u, v)))),
        dt=c.dt,
        steps=c.steps,
        seconds=r["seconds"],
    )
