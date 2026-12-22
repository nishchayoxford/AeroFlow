"""Opt in with a sourced v2206 shell. Runs a small, genuine SST case."""

import json


def test_native(tmp_path):
    from engineering.case import prepare, solve

    case = tmp_path / "sst"
    prepare(case, "coarse", 4.11, 5)
    assert "Mesh OK." in (case / "log.checkMesh").read_text()
    solve(case)
    result = json.loads((case / "summary.json").read_text())
    assert result["steps"] == 5 and result["cells"] == 20100
    assert result["yplus_max"] > 0
    assert result["settled"] is False
