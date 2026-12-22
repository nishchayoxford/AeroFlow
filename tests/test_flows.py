import numpy as np
import pytest


@pytest.mark.parametrize("name", ["vortex", "channel", "cavity"])
def test_benchmarks(name):
    from aeroflow.verify import measure

    value = measure(name, 32)
    assert value["error"] < dict(vortex=0.001, channel=0.002, cavity=0.025)[name]
    assert value["div_inf"] < 2e-10


def test_spatial_order():
    from aeroflow.verify import measure

    for name in ("vortex", "channel"):
        a, b = [measure(name, n)["error"] for n in (16, 32)]
        assert 3.8 < a / b < 4.2


def test_translating_vortex():
    # Galilean shift excites nonzero vorticity advection, unlike pure decay.
    from aeroflow.solver import simulate
    from aeroflow.verify import problem, vortex

    errors = []
    for n in (16, 32, 64):
        c = problem("vortex", n, 0.005)
        c.u += 0.45
        c.v -= 0.23
        a, b = vortex(c.x - 0.45, c.y + 0.23, 1.0, c.nu)
        r = simulate(c)
        errors.append(
            np.sqrt(np.mean((r["u"] - 0.45 - a) ** 2) + np.mean((r["v"] + 0.23 - b) ** 2))
        )
    assert errors[-1] < 0.001 and np.all(np.divide(errors[:-1], errors[1:]) > 3.7)
