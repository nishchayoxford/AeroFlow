"""Read native fields at full precision. Reintegrate the wall forces separately."""

import json
import re

import numpy as np

from .data import experiments


def values(path, wall=False):
    s = path.read_text()
    s = (
        s.split("boundaryField")[1].split("foil", 1)[1].split("}", 1)[0]
        if wall
        else s.split("internalField")[1].split("boundaryField")[0]
    )
    hit = re.search(r"nonuniform\s+List<(scalar|vector)>\s+(\d+)\s*\((.*?)\)\s*;", s, re.S)
    if hit is None:
        raise ValueError(path)
    q = np.fromstring(hit[3].replace("(", " ").replace(")", " "), sep=" ")
    if hit[1] == "vector":
        q = q.reshape(-1, 3)
    if len(q) != int(hit[2]) or not np.isfinite(q).all():
        raise ValueError(path)
    return q


def loads(case):
    f = case / "postProcessing/loads/0/coefficient.dat"
    keys = next(s.split()[1:] for s in f.read_text().splitlines() if s.startswith("# Time"))
    return np.loadtxt(f, usecols=[keys.index(k) for k in ("Time", "Cl", "Cd")], ndmin=2)


def summarise(case):
    row = json.loads((case / "settings.json").read_text())
    n = row["steps"]
    end = case / str(n)
    log = (case / "log.simpleFoam").read_text()
    if not log.strip().endswith("End") or "RAS turbulence model kOmegaSST" not in log:
        raise ValueError("check solver log")
    history = loads(case)
    if not np.isfinite(history).all() or not np.array_equal(history[:, 0], np.arange(1, n + 1)):
        raise ValueError("force clock")
    mesh = np.load(case / "mesh.npz")
    xy = mesh["xy"]
    w = int(mesh["w"])
    shape = np.subtract(xy.shape[:2], 1)
    p = values(end / "p").reshape(shape)
    U = values(end / "U").reshape(*shape, 3)
    curl = values(end / "vorticity").reshape(*shape, 3)
    if np.max(abs(U[..., 2])) > 1e-10:
        raise ValueError("not planar")
    if not re.search(r"foil\s*\{\s*type\s+zeroGradient;", (end / "p").read_text()):
        raise ValueError("wall pressure BC")
    cp = 2 * p[0, w:-w]
    yplus = values(end / "yPlus", True)
    tau = -values(end / "wallShearStress", True)[:, :2]
    wall = xy[0, w:-w]
    ds = np.diff(wall, axis=0)
    length = np.linalg.norm(ds, axis=1)
    tangential = (tau * ds).sum(axis=1) / length * np.sign(ds[:, 0])
    force = cp @ np.column_stack((ds[:, 1], -ds[:, 0])) + 2 * length @ tau
    a = np.radians(row["alpha"])
    c, s = np.cos(a), np.sin(a)
    check = force @ np.array([[-s, c], [c, s]])
    cl, cd = history[-1, 1:]
    dl, dd = np.ptp(history[-100:, 1:], axis=0)
    np.testing.assert_allclose(check, [cl, cd], rtol=0, atol=1e-8)
    exp = experiments()
    ref = exp[exp[:, 0] == row["alpha"]]
    if len(ref):
        row.update(
            cl_exp=ref[0, 1], cd_exp=ref[0, 2], cl_error=cl - ref[0, 1], cd_error=cd - ref[0, 2]
        )
    resid = {
        k: float(x) for k, x in re.findall(r"Solving for (\w+), Initial residual = ([^,]+),", log)
    }
    if not {"Ux", "Uy", "p", "k", "omega"} <= set(resid):
        raise ValueError("missing residual")
    ml = (case / "log.checkMesh").read_text()

    def metric(key):
        return float(ml.split(key)[-1].split()[0])

    row.update(
        cells=int(p.size),
        cl=cl,
        cd=cd,
        cl_range=dl,
        cd_range=dd,
        initial_residuals=resid,
        yplus_max=yplus.max(),
        yplus_median=np.median(yplus),
        yplus_below30=np.mean(yplus < 30),
        reintegration_error=max(abs(check - history[-1, 1:])),
        max_nonorth=metric("non-orthogonality Max:"),
        max_aspect=metric("Max aspect ratio ="),
        max_skew=metric("Max skewness ="),
        settled=bool(n >= 200 and dl < 0.001 and dd < 0.00005 and max(resid.values()) < 1e-4),
    )
    np.savez(
        case / "snapshot.npz",
        xy=xy,
        w=w,
        U=U[..., :2],
        p=p,
        omega=curl[..., 2],
        cp=cp,
        yp=yplus,
        tau=tangential,
        history=history,
    )
    (case / "summary.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    return row
