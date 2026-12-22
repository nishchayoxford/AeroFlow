"""Read-only checks against the retained Part A OpenFOAM case. Run via pytest."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "runs" / "laminar"


def test_prepared_case():
    assert (CASE / "log.checkMesh").exists(), "missing checked native case"
    log = (CASE / "log.checkMesh").read_text()
    assert "-allGeometry" in log and "-allTopology" in log
    assert "Mesh OK." in log and "Failed" not in log
    assert log.count("directions (1 1 0)") == 2
    cells = int(re.search(r"cells:\s+(\d+)", log)[1])
    assert 6000 <= cells <= 18000
    assert cells == int(re.search(r"prisms:\s+(\d+)", log)[1])
    boundary = (CASE / "constant/polyMesh/boundary").read_text()
    for name, kind in [
        ("foil", "wall"),
        ("east", "patch"),
        ("farfield", "patch"),
        ("frontBack", "empty"),
    ]:
        assert re.search(rf"{name}\s*\{{\s*type\s+{kind};", boundary)
    for source in (ROOT / "openfoam/case").glob("*/*"):
        target = CASE / source.relative_to(ROOT / "openfoam/case")
        assert source.read_bytes() == target.read_bytes(), source
    vel = (CASE / "0/U").read_text()
    u = np.array([np.cos(np.deg2rad(12)), np.sin(np.deg2rad(12)), 0])
    prescribed = re.findall(r"uniform\s+\((.*?)\);", vel)
    assert len(prescribed) == 2
    for xyz in prescribed:
        np.testing.assert_allclose(np.fromstring(xyz, sep=" "), u, atol=1e-15, rtol=0)
    assert "noSlip" in vel and "zeroGradient" in vel
    assert re.search(
        r"east\s*\{\s*type\s+fixedValue;\s*value\s+uniform\s+0;", (CASE / "0/p").read_text()
    )
    assert "0.001;" in (CASE / "constant/transportProperties").read_text()
    assert "laminar;" in (CASE / "constant/turbulenceProperties").read_text()
    assert "defaultFaces" not in boundary
    pins = (CASE / "inputs.sha256").read_text()
    for member in (CASE / "constant/polyMesh").rglob("*"):
        if member.is_file():
            assert f"  {member.relative_to(ROOT)}\n" in pins, f"missing mesh pin: {member}"
    subprocess.run(["sha256sum", "-c", CASE / "inputs.sha256"], cwd=ROOT, check=True)


def test_completed_run():
    assert (CASE / "log.pimpleFoam").exists(), "missing transient run"
    log = (CASE / "log.pimpleFoam").read_text()
    assert log.strip().endswith("End") and "FOAM FATAL" not in log
    assert "laminar" in log and "nProcs : 1" in log
    times = np.array(re.findall("^Time = (\\S+)$", log, re.MULTILINE), float)
    np.testing.assert_allclose(times, np.arange(1, 1001) / 1000, atol=1e-12, rtol=0)
    max_co = np.array(re.findall("^Courant Number.* max: (\\S+)", log, re.MULTILINE), float)
    assert max_co.size >= times.size and np.all((0 < max_co) & (max_co < 1))
    for name in ("U", "p", "C", "phi", "uniform/time"):
        assert (CASE / "1" / name).stat().st_size > 0
    stamp = (CASE / "1/uniform/time").read_text()
    assert int(re.search(r"index\s+(\d+);", stamp)[1]) == len(times)
    assert abs(float(re.search(r"value\s+([^;]+);", stamp)[1]) - 1.0) < 1e-12
    data = np.loadtxt(CASE / "postProcessing/forceCoeffs/0/coefficient.dat")
    np.testing.assert_array_equal(data[:, 0], times)
    assert np.isfinite(data).all() and data.shape[1] >= 3
    assert (CASE / "postProcessing/loads/0/force.dat").is_file()
    wall, rss, status = (CASE / "timing.txt").read_text().split()
    assert 0 < float(wall) < 720 and int(rss) > 0 and int(status) == 0
    subprocess.run(["sha256sum", "-c", CASE / "outputs.sha256"], cwd=ROOT, check=True)


def test_export_matches_native():
    fields = ROOT / "runs/laminar-fields.npz"
    assert fields.exists(), "missing Part A handoff"
    output = ROOT / "results/laminar"
    summary = json.loads((output / "summary.json").read_text())
    wall, rss, _status = (CASE / "timing.txt").read_text().split()
    assert summary["wall_seconds"] == float(wall) and summary["peak_rss_kib"] == int(rss)
    assert summary["nu"] == 0.001 and summary["re"] == 1000 and summary["alpha_deg"] == 12
    assert summary["dt"] == 0.001 and summary["time"] == 1 and summary["steps"] == 1000
    assert summary["span"] == summary["area_ref"] == 0.1
    assert 0 < summary["max_courant"] < 1 and summary["threads"] == 1
    assert summary["sha256"] == {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (fields, output / "forces.csv")
    }
    n = int(re.search(r"cells:\s+(\d+)", (CASE / "log.checkMesh").read_text())[1])
    with np.load(fields, allow_pickle=False) as arrays:
        assert summary["cells"] == n and set(arrays.files) == {"x", "y", "u", "v", "p"}
        for name, components in [("Cx", "x"), ("Cy", "y"), ("U", "uv"), ("p", "p")]:
            block = (CASE / "1" / name).read_text().split("\n(\n", 1)[1].split("\n)")[0]
            native = np.array([row.strip("()").split() for row in block.splitlines()], float)
            for j, key in enumerate(components):
                a = arrays[key]
                assert a.shape == (n,) and a.dtype == np.float64 and np.isfinite(a).all()
                np.testing.assert_array_equal(a, native[:, j])
    csv = output / "forces.csv"
    assert csv.read_text().splitlines()[0] == "time,cl,cd"
    data = np.loadtxt(csv, delimiter=",", skiprows=1)
    native = np.loadtxt(CASE / "postProcessing/forceCoeffs/0/coefficient.dat")
    np.testing.assert_array_equal(data, native[:, [0, 2, 1]])
    assert (summary["cl"], summary["cd"]) == tuple(data[-1, 1:])
    # Independently rotate pressure + viscous forces in global Cartesian axes.
    forces = np.loadtxt(CASE / "postProcessing/loads/0/force.dat")
    np.testing.assert_array_equal(data[:, 0], forces[:, 0])
    theta = np.deg2rad(12)
    dx, dy = np.cos(theta), np.sin(theta)
    fx, fy = (forces[:, 4:6] + forces[:, 7:9]).T
    projected = np.column_stack((fy * dx - fx * dy, fx * dx + fy * dy)) / (0.5 * 0.1)
    np.testing.assert_allclose(data[:, 1:], projected, rtol=1e-13, atol=1e-13)


def test_native_wall_and_final_fluxes():
    mesh = CASE / "constant/polyMesh"
    boundary = (mesh / "boundary").read_text()

    def block(name):
        return (mesh / name).read_text().split("\n(\n")[1].split("\n)")[0].splitlines()

    def patch(name):
        entry = boundary.split(name)[1].split("}")[0]
        start = int(re.search(r"startFace\s+(\d+)", entry)[1])
        return slice(start, start + int(re.search(r"nFaces\s+(\d+)", entry)[1]))

    owner = np.array(block("owner"), int)
    neighbour = np.array(block("neighbour"), int)
    points = np.array([row.strip("()").split() for row in block("points")], float)
    wall = patch("foil")
    quads = np.array([row[2:-1].split() for row in block("faces")[wall]], int)
    assert quads.shape == (256, 4)
    vertices = points[quads]
    a, b = vertices[vertices[:, :, 2] == 0, :2].reshape(-1, 2, 2).transpose(1, 0, 2)
    with np.load(ROOT / "runs/laminar-fields.npz") as fields:
        owners = np.column_stack((fields["x"], fields["y"]))[owner[wall]]
    tangent = b - a
    length = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack((tangent[:, 1], -tangent[:, 0])) / length[:, None]
    spacing = abs(np.sum(normal * (owners - a), axis=1))
    assert np.all((length > 0) & (length < 0.01)) and np.all(spacing > 0)
    print("wall length, first-centre distance:", length.min(), length.max(), spacing.min(), spacing.max())

    text = (CASE / "1/phi").read_text()
    flux = np.zeros(len(owner))
    for name in ("internalField", "farfield", "east"):
        values = text.split(name)[1].split("\n(\n")[1].split("\n)")[0]
        faces = slice(len(neighbour)) if name == "internalField" else patch(name)
        flux[faces] = np.fromstring(values, sep=" ")
    assert re.search(r"foil\s*\{[^}]*value\s+uniform 0;", text)
    assert re.search(r"frontBack\s*\{[^}]*type\s+empty;", text)
    balance = np.bincount(owner, weights=flux)
    np.add.at(balance, neighbour, -flux[: len(neighbour)])
    print("max absolute net cell flux, net boundary flux:", abs(balance).max(), flux[len(neighbour):].sum())
    assert abs(balance).max() < 1e-10 and abs(flux[len(neighbour):].sum()) < 1e-10
