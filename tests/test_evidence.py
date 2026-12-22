"""Guard published figures against mixing clocks, machines or numerical cases."""

import json
from pathlib import Path

import pytest


def report():
    return json.loads(Path("results/numerics/colab.json").read_text())


def test_t4_evidence():
    from scripts.performance import audit

    summary = audit(report())
    assert summary["cuda"]["repeat"] == 3
    assert summary["cuda"]["advance_wall_s"] == pytest.approx(0.895724285)
    assert summary["cuda"]["max_field_error"] < 3e-14
    assert summary["omp1"]["seconds"] / summary["cuda"]["seconds"] == pytest.approx(
        2.93748, rel=1e-5
    )


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("steps", 801),
        ("t", 0.5),
        ("nx", 154),
        ("ms_per_step", 0),
        ("net_flux", float("nan")),
        ("div_inf", 0.01),
        ("cl", 0.7),
        ("device_array_bytes", 0),
        ("residual_inf", 0.5),
    ],
)
def test_corrupt_repeat(field, wrong):
    from scripts.performance import audit

    data = report()
    data["workers"][-1]["runs"][1][field] = wrong
    with pytest.raises(ValueError):
        audit(data)


def test_wrong_baseline():
    from scripts.performance import audit

    data = report()
    data["workers"][1]["threads"] = 4
    with pytest.raises(ValueError):
        audit(data)
