"""Short unsteady diagnostic from an existing steady-iteration field, not a time average."""

import json
import re
import shutil
from pathlib import Path

import numpy as np

from .case import command
from .poly import foam
from .reduce import loads, values


def transient(src, dst, steps, dt):
    cfg = json.loads((src / "summary.json").read_text())
    donor = src / str(cfg["steps"])
    dst.mkdir(exist_ok=False, parents=True)
    shutil.copytree(src / "constant", dst / "constant")
    (dst / "0").mkdir()
    for key in ("p", "U", "phi", "k", "omega", "nut"):
        shutil.copyfile(donor / key, dst / "0" / key)
    system = dst / "system"

    def body(key):
        return (src / "system" / key).read_text().split("}", 1)[1]

    control = body("controlDict").replace("simpleFoam", "pimpleFoam")
    control = re.sub(
        r"endTime \d+; deltaT 1;", f"endTime {steps * dt:.12g}; deltaT {dt:.12g};", control
    )
    foam(
        system / "controlDict",
        control.replace(f"writeInterval {cfg['steps']};", f"writeInterval {steps};", 1),
    )
    foam(
        system / "fvSchemes",
        body("fvSchemes").replace("steadyState", "backward").replace("bounded Gauss", "Gauss"),
    )
    foam(
        system / "fvSolution",
        """
solvers
{
 p { solver GAMG; tolerance 1e-8; relTol 0.05; smoother GaussSeidel; }
 pFinal { $p; relTol 0; }
 "(U|k|omega).*" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-9; relTol 0.01; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 0; }
""",
    )
    command(dst, "checkMesh", "-allTopology", "-allGeometry")
    ml = (dst / "log.checkMesh").read_text()
    if "Mesh OK." not in ml or "Failed " in ml:
        raise ValueError("mesh rejected")
    command(dst, "pimpleFoam")
    log = (dst / "log.pimpleFoam").read_text()
    hist = loads(dst)
    co = np.array([float(x) for x in re.findall(r"Courant Number mean: \S+ max: (\S+)", log)])
    if not log.strip().endswith("End") or len(co) < steps or not np.isfinite(hist).all():
        raise ValueError("incomplete restart")
    np.testing.assert_allclose(hist[:, 0], dt * np.arange(1, steps + 1), rtol=1e-10, atol=1e-13)
    end = dst / f"{steps * dt:.12g}"
    for key in ("p", "U", "vorticity"):
        if len(values(end / key)) != cfg["cells"]:
            raise ValueError("field length")
    row = dict(
        alpha=cfg["alpha"],
        steps=steps,
        dt=dt,
        end=steps * dt,
        donor_steps=cfg["steps"],
        max_co=co.max(),
        cl=hist[-1, 1],
        cd=hist[-1, 2],
        cl_range=np.ptp(hist[:, 1]),
        cd_range=np.ptp(hist[:, 2]),
    )
    (dst / "summary.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    return row


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--dt", type=float, default=0.00025)
    args = p.parse_args()
    print(transient(args.source, args.destination, args.steps, args.dt))
