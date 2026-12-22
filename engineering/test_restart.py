import numpy as np


def test_restart(tmp_path):
    from engineering.case import prepare, solve
    from engineering.restart import transient

    case = tmp_path / "initial"
    prepare(case, "coarse", 4.11, 6)
    solve(case)
    row = transient(case, tmp_path / "restart", 5, 0.0001)
    assert row["steps"] == 5 and np.isclose(row["end"], 0.0005) and row["max_co"] > 0
