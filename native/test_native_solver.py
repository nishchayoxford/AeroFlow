"""Run explicitly after CMake. Set AEROFLOW_LIB for a CUDA build."""

import numpy as np
import pytest

from aeroflow.solver import simulate
from aeroflow.verify import measure, problem


@pytest.mark.parametrize("name", ["vortex", "channel", "cavity"])
def test_native_flow(name):
    from aeroflow.native import advance

    m = measure(name, 32, advance)
    assert (
        m["div_inf"] < 2e-10 and m["error"] < dict(vortex=0.001, channel=0.002, cavity=0.025)[name]
    )
    c = problem(name, 16)
    c.steps = 20
    a, b = simulate(c), advance(c)
    for key in ("u", "v", "p", "us", "vs"):
        np.testing.assert_allclose(b[key], a[key], rtol=1e-10, atol=3e-11)


def test_foil_parity():
    from aeroflow.foil import diagnostics, foil
    from aeroflow.native import advance

    c = foil(n=32, end=0.1)
    a, b = simulate(c), advance(c)
    assert diagnostics(c, b)["div_inf"] < 2e-10
    for key in ("u", "v", "p", "us", "vs"):
        np.testing.assert_allclose(b[key], a[key], rtol=1e-9, atol=1e-10)


def test_reject_bad_shape():
    from aeroflow.native import validate

    c = problem("vortex", 16)
    c.u = c.u[:-1]
    with pytest.raises(ValueError):
        validate(c)
