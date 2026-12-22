import json
import subprocess
import sys


def test_benchmark(tmp_path):
    out = tmp_path / "sample.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "aeroflow.benchmark",
            str(out),
            "--modes",
            "python",
            "--repeat",
            "1",
            "--config",
            "cases/smoke.toml",
        ],
        check=True,
    )
    data = json.loads(out.read_text())
    row = data["workers"][0]
    assert row["process_wall_s"] > row["runs"][0]["seconds"] > 0 and row["peak_kib"] > 0
    assert row["runs"][0]["t"] == 0.025 and row["runs"][0]["steps"] == 20
    assert row["runs"][0]["div_inf"] < 1.0e-9
