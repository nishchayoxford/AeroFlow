"""Regression on the public, aggregate-only trace artifact."""

import json
from pathlib import Path

import pytest


def test_parity_trace():
    from scripts.profile_gpu import check

    summary = json.loads(Path("results/numerics/profile.json").read_text())
    check(summary)
    assert summary["device"] == "Tesla T4"
    assert summary["steps"] == 80
    assert summary["kernel_count"] == 1280
    assert 93 < summary["gemm_pct"] < 94
    summary["copies_during_march"] = 1
    with pytest.raises(ValueError):
        check(summary)
