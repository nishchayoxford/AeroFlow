"""Small C ABI: Python supplies immutable geometry; native code owns the step loop."""

import ctypes as ct
import os
from pathlib import Path

import numpy as np


class Parameters(ct.Structure):
    _fields_ = [(s, ct.c_int) for s in ("nx", "ny", "steps", "kind")] + [
        (s, ct.c_double) for s in ("dt", "nu", "force", "U", "V", "eta")
    ]


def validate(c):
    nx, ny = len(c.dx), len(c.dy)
    p = c.P
    if max(nx, ny) ** 2 >= 2**31 or not 1 <= c.steps < 2**31:
        raise ValueError("invalid native dimensions")
    for a, shape in [
        (c.u, (ny, nx + 1)),
        (c.v, (ny + 1, nx)),
        (c.mu, (ny, nx + 1)),
        (c.mv, (ny + 1, nx)),
        (p.X, (nx, nx)),
        (p.Fx, (nx, nx)),
        (p.Y, (ny, ny)),
        (p.Fy, (ny, ny)),
        (p.inverse, (ny, nx)),
        (c.dx, (nx,)),
        (c.dy, (ny,)),
    ]:
        if a.shape != shape or not a.flags.aligned:
            raise ValueError("invalid native buffer")


def advance(c):
    validate(c)
    lib = ct.CDLL(str(Path(os.getenv("AEROFLOW_LIB", "build/libaero.so")).resolve()))
    fn = lib.advance
    fn.argtypes = [ct.POINTER(Parameters), ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_double)]
    fn.restype = ct.c_int
    params = Parameters(
        len(c.dx),
        len(c.dy),
        c.steps,
        ("vortex", "channel", "cavity", "foil").index(c.name),
        c.dt,
        c.nu,
        c.force,
        c.U,
        c.V,
        c.eta,
    )
    p = c.P
    arrays = [
        c.dx,
        c.dy,
        c.mu,
        c.mv,
        p.X,
        p.Y,
        p.Fx,
        p.Fy,
        p.inverse,
        c.u.copy(),
        c.v.copy(),
        np.empty_like(p.inverse),
        np.empty_like(c.u),
        np.empty_like(c.v),
    ]
    if not all(a.flags.c_contiguous and a.dtype == np.float64 for a in arrays):
        raise ValueError("expected contiguous binary64")
    pointers = (ct.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))
    timers = (ct.c_double * 3)()
    error = fn(ct.byref(params), pointers, timers)
    if error:
        raise RuntimeError(f"native advance failed: {error}")
    return dict(
        zip(("u", "v", "p", "us", "vs"), arrays[9:], strict=True),
        seconds=timers[0],
        pressure_seconds=timers[1],
        device_bytes=timers[2],
    )
