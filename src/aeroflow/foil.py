"""Stretched Cartesian grid and Brinkman reaction diagnostics (unit chord and speed)."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq

from .geometry import thickness
from .solver import Problem, mid


def extension(length, h):
    # Smoothly stretch the outer cells, while fitting the exact endpoint.
    n = int(np.ceil(np.log1p(0.10 * length / h) / np.log(1.10)))
    j = np.arange(1, n + 1)
    ratio = brentq(lambda r: h * sum(r**j) - length, 1.0, 1.2)
    return np.cumsum(h * ratio**j)


def axis(a, b, lo, hi, n):
    middle = np.linspace(a, b, round((b - a) * n) + 1)
    return np.r_[a - extension(a - lo, 1 / n)[::-1], middle, b + extension(hi - b, 1 / n)]


def fraction(x, y, h):
    # Only nonzero in the constant-spacing core. Midpoint quadrature on a dual volume.
    mu = np.zeros((len(y), len(x)))
    for ox in (np.arange(6) + 0.5) / 6 - 0.5:
        height = thickness(x + ox * h)
        for oy in (np.arange(6) + 0.5) / 6 - 0.5:
            mu += abs(y[:, None] + oy * h) < height
    return mu / 36


def foil(n=48, alpha=12.0, dt=0.00125, end=1.0, eta=0.0025, far=1.0, stride=10):
    if n < 16 or n % 4 or min(eta, end, dt) <= 0 or far < 1:
        raise ValueError("invalid foil case")
    if dt * (1 / eta + 8 * 0.001 * n * n) > 1.5 or 3 * n * dt > 0.55:
        raise ValueError("stability limit exceeded")
    steps = round(end / dt)
    if steps < 1 or abs(end - dt * steps) > 1e-12:
        raise ValueError("end must be a multiple of dt")
    x = axis(-0.25, 1.5, -4 * far, 1 + 8 * far, n)
    y = axis(-0.25, 0.25, -5 * far, 5 * far, n)
    u, v = np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
    c = Problem(
        "foil",
        x,
        y,
        0.001,
        dt,
        steps,
        np.full((len(y) - 1, len(x)), u),
        np.full((len(y), len(x) - 1), v),
        U=u,
        V=v,
        eta=eta,
        stride=stride,
    )
    c.mu = fraction(x, mid(y), 1 / n)
    c.mv = fraction(mid(x), y, 1 / n)
    return c


def sample(c, n, u, v):
    h = min(c.dx.min(), c.dy.min())
    fx = (c.mu * u).sum() * h**2 / c.eta
    fy = (c.mv * v).sum() * h**2 / c.eta
    slip = np.sqrt((c.mu * u**2).sum() / c.mu.sum() + (c.mv * v**2).sum() / c.mv.sum())
    cfl = c.dt * (np.max(abs(u)) + np.max(abs(v))) / h
    div = np.max(abs(c.P.div(u, v)))
    if not np.isfinite([fx, fy, slip, cfl, div]).all() or cfl > 0.55:
        raise FloatingPointError("invalid flow or CFL")
    return n * c.dt, 2 * (c.U * fy - c.V * fx), 2 * (c.U * fx + c.V * fy), slip, cfl, div


def diagnostics(c, r):
    t, cl, cd, slip, cfl, div = sample(c, c.steps, r["u"], r["v"])
    b = -c.P.div(r["us"], r["vs"]) / c.dt
    res = np.max(abs(c.P.matrix @ r["p"].ravel() - b.ravel()))
    flux = c.dy @ (r["u"][:, -1] - r["u"][:, 0]) + (r["v"][-1] - r["v"][0]) @ c.dx
    return dict(
        t=t,
        cl=cl,
        cd=cd,
        slip=slip,
        cfl=cfl,
        div_inf=div,
        net_flux=abs(flux),
        residual_inf=res,
        nx=len(c.dx),
        ny=len(c.dy),
        steps=c.steps,
        dt=c.dt,
        eta=c.eta,
    )


def fields(c, r):
    u = mid(r["u"].T).T
    v = mid(r["v"])
    omega = np.gradient(v, mid(c.x), axis=1) - np.gradient(u, mid(c.y), axis=0)
    return u, v, omega


def profile(c, r):
    # Fluid-side proxy: not an extrapolated surface traction.
    x = np.linspace(0.02, 0.98, 97)
    y = thickness(x) + 2 * min(c.dy)
    f = RegularGridInterpolator((mid(c.y), mid(c.x)), r["p"])
    return np.column_stack((x, 2 * f((y, x)), 2 * f((-y, x))))
