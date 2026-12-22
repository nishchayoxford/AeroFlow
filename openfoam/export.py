"""Extract native v2206 ASCII cell data without smoothing or interpolation."""

import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from openfoam.mesh import checked_cells


def read_fields(snapshot, cells):
    raw = {}
    for name, kind, cols in [("C", "vector", 3), ("U", "vector", 3), ("p", "scalar", 1)]:
        text = (snapshot / name).read_text()
        match = re.search(
            rf"internalField\s+nonuniform\s+List<{kind}>\s+(\d+)\s+\(\s*\n(.*?)\n\)\s*;",
            text,
            re.DOTALL,
        )
        if not match or int(match[1]) != cells:
            raise ValueError(f"wrong internal field or cell count in {name}")
        rows = match[2].replace("(", "").replace(")", "").splitlines()
        array = np.loadtxt(rows, dtype=np.float64, ndmin=2)
        if array.shape != (cells, cols) or not np.isfinite(array).all():
            raise ValueError(f"invalid field {name}")
        raw[name] = array
    x, y, z = raw["C"].T
    u, v, w = raw["U"].T
    if np.max(abs(z - 0.05)) > 1e-12 or np.max(abs(w)) > 1e-12:
        raise ValueError("not a planar single-layer solution")
    return {"x": x, "y": y, "u": u, "v": v, "p": raw["p"][:, 0]}


def read_forces(records, clock):
    lines = records.splitlines()
    if not any(line.split() == ["#", "Time", "Cd", "Cl"] for line in lines):
        raise ValueError("expected native Time Cd Cl header")
    data = np.loadtxt(lines, ndmin=2)
    if (
        data.shape != (len(clock), 3)
        or not np.isfinite(data).all()
        or not np.array_equal(data[:, 0], clock)
    ):
        raise ValueError("incomplete or invalid force history")
    return data[:, [0, 2, 1]]


def check_outputs(root):
    case = root / "runs/laminar"
    manifest = case / "outputs.sha256"
    pins = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
    required = {
        "launch.sha256", "log.pimpleFoam", "log.centres", "timing.txt", "1/C", "1/U", "1/p",
        "1/phi", "1/uniform/time", "postProcessing/loads/0/force.dat",
        "postProcessing/forceCoeffs/0/coefficient.dat",
    }
    missing = {f"runs/laminar/{name}" for name in required} - pins
    if missing:
        raise ValueError(f"missing output hashes: {sorted(missing)}")
    if subprocess.run(["sha256sum", "-c", "--status", manifest], cwd=root, check=False).returncode:
        raise ValueError("native files changed since completion")


def main():
    root = Path(__file__).resolve().parents[1]
    case = root / "runs/laminar"
    results = root / "results/laminar"
    archive = root / "runs/laminar-fields.npz"
    csv = results / "forces.csv"
    report = results / "summary.json"
    for path in (case.parent, case, results.parent, results, archive, csv, report):
        if path.is_symlink():
            raise ValueError(f"refusing symlink: {path}")
    check_outputs(root)
    for stage in ("source", "inputs", "launch"):
        subprocess.run(
            ["sha256sum", "-c", "--quiet", case / f"{stage}.sha256"], cwd=root, check=True
        )
    cells = checked_cells((case / "log.checkMesh").read_text())
    log = (case / "log.pimpleFoam").read_text()
    clock = np.arange(1, 1001) / 1000
    times = np.array(re.findall(r"^Time = (\S+)$", log, re.MULTILINE), float)
    courant = np.array(re.findall(r"^Courant Number.* max: (\S+)", log, re.MULTILINE), float)
    wall, rss, status = (case / "timing.txt").read_text().split()
    if (
        status != "0"
        or not log.rstrip().endswith("End")
        or not np.array_equal(times, clock)
        or courant.size < clock.size
        or not np.all((0 < courant) & (courant < 1))
    ):
        raise ValueError("invalid solver log, clock or Courant number")
    fields = read_fields(case / "1", cells)
    data = read_forces((case / "postProcessing/forceCoeffs/0/coefficient.dat").read_text(), clock)
    snapshot, history = io.BytesIO(), io.StringIO()
    np.savez_compressed(snapshot, **fields)
    np.savetxt(
        history,
        data,
        fmt=["%.3f", "%.17g", "%.17g"],
        header="time,cl,cd",
        delimiter=",",
        comments="",
    )
    products = {archive: snapshot.getvalue(), csv: history.getvalue().encode()}
    summary = {
        "solver": "pimpleFoam",
        "openfoam": "v2206",
        "model": "laminar",
        "threads": 1,
        "cells": cells,
        "profile": "NACA 0012 TMR sharp",
        "domain": [[-4, 9], [-5, 5]],
        "alpha_deg": 12,
        "speed": 1,
        "chord": 1,
        "density": 1,
        "span": 0.1,
        "area_ref": 0.1,
        "nu": 0.001,
        "re": 1000,
        "dt": 0.001,
        "steps": len(clock),
        "time": float(times[-1]),
        "max_courant": float(courant.max()),
        "cl": float(data[-1, 1]),
        "cd": float(data[-1, 2]),
        "wall_seconds": float(wall),
        "peak_rss_kib": int(rss),
        "timing_scope": "serial pimpleFoam process including field and load writes",
        "sha256": {path.name: hashlib.sha256(blob).hexdigest() for path, blob in products.items()},
    }
    products[report] = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()
    for path, blob in products.items():
        if path.exists() and path.read_bytes() != blob:
            raise FileExistsError(f"refusing to replace {path}")
    results.mkdir(parents=True, exist_ok=True)
    for path, blob in products.items():
        if not path.exists():
            with path.open("xb") as stream:
                stream.write(blob)
    print(products[report].decode(), end="")


if __name__ == "__main__":
    main()
