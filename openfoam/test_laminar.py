"""Part A only. No solver launch or writes to the retained case."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from openfoam import export, mesh

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def test_accept_only_checked_planar_mesh():
    assert hasattr(mesh, "checked_cells"), "missing checkMesh output gate"
    log = """    cells:  8200
    Mesh has 2 geometric (non-empty/wedge) directions (1 1 0)
    Mesh has 2 solution (non-empty) directions (1 1 0)
Mesh OK.
End
"""
    assert mesh.checked_cells(log) == 8200
    for bad in [
        log.replace("Mesh OK.", ""),
        log + "Failed 1 mesh checks.\n",
        log.replace("8200", "19000"),
        log.replace("8200", "5999"),
        log.replace("1 1 0", "1 1 1"),
        log.replace("solution", "missing"),
    ]:
        with pytest.raises(ValueError):
            mesh.checked_cells(bad)


def test_body_fitted_sharp_profile_in_gmsh():
    with tempfile.TemporaryDirectory(prefix="laminar-test-", dir=RUNS) as base:
        geo = Path(base) / "foil.geo"
        geo.write_text(mesh.geometry())
        subprocess.run(
            ["gmsh", "-3", "-nt", "1", "-format", "msh2", "-v", "2", geo.name],
            cwd=base,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            check=True,
        )
        text = geo.with_suffix(".msh").read_text()
    nodes = np.loadtxt(text.split("$Nodes\n")[1].split("$EndNodes")[0].splitlines()[1:])
    np.testing.assert_array_equal(nodes[:, 0], np.arange(1, len(nodes) + 1))
    xyz = nodes[:, 1:]
    np.testing.assert_array_equal(np.unique(xyz[:, 2]), [0, 0.1])
    np.testing.assert_array_equal([xyz.min(0), xyz.max(0)], [[-4, -5, 0], [9, 5, 0.1]])
    groups = {
        name.strip('"'): int(tag)
        for dim, tag, name in (
            s.split()
            for s in text.split("$PhysicalNames\n")[1]
            .split("$EndPhysicalNames")[0]
            .splitlines()[1:]
        )
    }
    assert set(groups) == {"farfield", "east", "foil", "frontBack", "fluid"}
    elems = [
        list(map(int, s.split()))
        for s in text.split("$Elements\n")[1].split("$EndElements")[0].splitlines()[1:]
    ]
    cells = [e for e in elems if e[1] == 6]
    assert 6000 <= len(cells) <= 18000
    wall = [e[-4:] for e in elems if e[1] == 3 and e[3] == groups["foil"]]
    assert len(wall) >= 200
    profile = np.unique(xyz[np.array(wall).ravel() - 1, :2], axis=0)
    assert len(profile) == len(wall)
    np.testing.assert_array_equal(profile[[0, -1]], [[0.0, 0.0], [1.0, 0.0]])
    x, y = profile[1:-1].T
    z = 1.008930411365 * x
    target = (
        0.6
        / 1.008930411365
        * (0.2969 * z**0.5 - 0.126 * z - 0.3516 * z**2 + 0.2843 * z**3 - 0.1015 * z**4)
    )
    np.testing.assert_allclose(abs(y), target, atol=2e-14, rtol=0)
    np.testing.assert_array_equal(x[y > 0], x[y < 0])


def test_snapshot_uses_internal_data_in_cell_order():
    fixtures = {"C": "(1 2 0.05)\n(-2 1 0.05)", "U": "(-1 3 0)\n(7 -8 0)", "p": "9\n-1"}
    with tempfile.TemporaryDirectory(prefix="laminar-test-", dir=RUNS) as base:
        for name, rows in fixtures.items():
            kind = "scalar" if name == "p" else "vector"
            (Path(base) / name).write_text(
                f"internalField nonuniform List<{kind}>\n2\n(\n{rows}\n)\n;\n"
                "boundaryField { foil { value uniform 50; } }\n"
            )
        fields = export.read_fields(Path(base), 2)
        expected = {"x": [1, -2], "y": [2, 1], "u": [-1, 7], "v": [3, -8], "p": [9, -1]}
        assert set(fields) == set(expected)
        for name, values in expected.items():
            assert fields[name].dtype == np.float64
            np.testing.assert_array_equal(fields[name], values)
        with pytest.raises(ValueError):
            export.read_fields(Path(base), 3)
        p = Path(base) / "p"
        p.write_text(p.read_text().replace("-1", "nan"))
        with pytest.raises(ValueError):
            export.read_fields(Path(base), 2)


def test_coefficients_are_signed_lift_then_drag_on_full_clock():
    assert hasattr(export, "read_forces"), "missing coefficient reduction"
    records = "# Time Cd Cl\n0.5 0.3 -2\n1 -0.7 1.5\n"
    clock = np.array([0.5, 1])
    result = export.read_forces(records, clock)
    np.testing.assert_array_equal(result, [[0.5, -2, 0.3], [1, 1.5, -0.7]])
    for wrong in [
        records.replace("0.3", "inf"),
        records.replace("Cl", "Cl(f)"),
        records.replace("0.5", "1"),
        records.split("1 -")[0],
    ]:
        with pytest.raises(ValueError):
            export.read_forces(wrong, clock)


def test_native_output_identity_requires_every_consumed_file():
    assert hasattr(export, "check_outputs"), "missing native output inventory gate"
    with tempfile.TemporaryDirectory(prefix="laminar-test-", dir=RUNS) as base:
        root = Path(base)
        case = root / "runs/laminar"
        names = [
            "launch.sha256", "log.pimpleFoam", "log.centres", "timing.txt", "1/C", "1/U", "1/p",
            "1/phi", "1/uniform/time", "postProcessing/loads/0/force.dat",
            "postProcessing/forceCoeffs/0/coefficient.dat",
        ]
        lines = []
        for name in names:
            path = case / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"42")
            lines.append(f"{hashlib.sha256(b'42').hexdigest()}  {path.relative_to(root)}\n")
        pins = case / "outputs.sha256"
        pins.write_text("".join(lines))
        export.check_outputs(root)
        pins.write_text("".join(lines[:-1]))
        with pytest.raises(ValueError, match="missing"):
            export.check_outputs(root)
        pins.write_text("".join(lines))
        (case / "1/U").write_bytes(b"43")
        with pytest.raises(ValueError, match="changed"):
            export.check_outputs(root)
