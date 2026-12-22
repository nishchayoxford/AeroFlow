import numpy as np


def test_run_snapshot(tmp_path):
    from aeroflow.study import record

    stats = record(tmp_path / "smoke", dict(n=32, end=0.025, stride=5))
    z = np.load(tmp_path / "smoke/flow.npz")
    assert z["history"].shape == (4, 6) and z["history"][-1, 0] == 0.025
    assert np.all(np.isfinite(z["omega"])) and stats["cl"] > 0
    div = np.diff(z["u"]) / np.diff(z["x"]) + np.diff(z["v"], axis=0) / np.diff(z["y"])[:, None]
    assert abs(div).max() < 1e-10


def test_temporal_order():
    from aeroflow.study import time_errors

    errors = time_errors()
    assert np.all(
        (np.array(errors[:-1]) / errors[1:] > 3.8) & (np.array(errors[:-1]) / errors[1:] < 4.2)
    )
