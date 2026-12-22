"""Prepare an explicitly named case in a fresh directory. Requires a sourced v2206."""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np

from .mesh import cgrid
from .poly import SPAN, foam, write_mesh


def command(case, exe, *args):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (case / ("log." + exe)).open("x") as log:
        subprocess.run(
            [exe, *args], cwd=case, stdout=log, stderr=subprocess.STDOUT, check=True, env=env
        )


def prepare(case, level, alpha, steps):
    a, w = cgrid(level)
    angle = np.radians(alpha)
    u, v = np.cos(angle), np.sin(angle)
    case.mkdir(parents=True, exist_ok=False)
    np.savez(case / "mesh.npz", xy=a, w=w)
    write_mesh(case / "constant/polyMesh", a, w, (u, v))
    (case / "settings.json").write_text(json.dumps(dict(level=level, alpha=alpha, steps=steps)))
    system = case / "system"
    foam(
        system / "controlDict",
        f"""
application simpleFoam;
startFrom startTime; startTime 0; stopAt endTime; endTime {steps}; deltaT 1;
writeControl timeStep; writeInterval {steps}; writeFormat ascii; writeCompression off;
writePrecision 16; timePrecision 12; runTimeModifiable false;
functions
{{
    loads
    {{
        type forceCoeffs; libs (forces); patches (foil); rho rhoInf; rhoInf 1;
        CofR (0.25 0 0); dragDir ({u} {v} 0); liftDir ({-v} {u} 0); pitchAxis (0 0 1);
        magUInf 1; lRef 1; Aref {SPAN}; writeControl timeStep; writeInterval 1;
    }}
    yPlus {{ type yPlus; libs (fieldFunctionObjects); useWallFunction true; executeControl writeTime; writeControl writeTime; }}
    wallShearStress {{ type wallShearStress; libs (fieldFunctionObjects); patches (foil); executeControl writeTime; writeControl writeTime; }}
    vorticity {{ type vorticity; libs (fieldFunctionObjects); executeControl writeTime; writeControl writeTime; }}
}}
""",
    )
    foam(
        system / "fvSchemes",
        """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss linearUpwind grad(U);
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
""",
    )
    foam(
        system / "fvSolution",
        """
solvers
{
    p { solver GAMG; tolerance 1e-9; relTol 0.05; smoother GaussSeidel; nCellsInCoarsestLevel 20; }
    "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.1; nSweeps 2; }
}
SIMPLE { nNonOrthogonalCorrectors 0; consistent yes; }
relaxationFactors { fields { p 0.3; } equations { U 0.7; k 0.65; omega 0.65; } }
""",
    )
    foam(
        case / "constant/transportProperties",
        "transportModel Newtonian; nu [0 2 -1 0 0 0 0] 1.6666666666666668e-7;",
    )
    foam(
        case / "constant/turbulenceProperties",
        "simulationType RAS; RAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }",
    )
    k = 1.5 * 0.00052**2
    nut = 0.009 / 6e6
    for name, dim, val, wall in [
        ("U", "1 -1", f"({u} {v} 0)", "noSlip"),
        ("p", "2 -2", "0", "zeroGradient"),
        ("k", "2 -2", str(k), "kqRWallFunction; value uniform 0"),
        ("omega", "0 -1", str(k / nut), "omegaWallFunction; value uniform 1"),
        ("nut", "2 -1", str(nut), "nutUSpaldingWallFunction; value uniform 0"),
    ]:
        inlet = f"fixedValue; value uniform {val}"
        outlet = f"inletOutlet; inletValue uniform {val}; value uniform {val}"
        if name == "p":
            inlet, outlet = "zeroGradient", "fixedValue; value uniform 0"
        if name == "nut":
            inlet = outlet = f"calculated; value uniform {val}"
        foam(
            case / "0" / name,
            f"""dimensions [0 {dim} 0 0 0 0];
internalField uniform {val};
boundaryField
{{
    inlet {{ type {inlet}; }}
    outlet {{ type {outlet}; }}
    foil {{ type {wall}; }}
    emptySides {{ type empty; }}
}}""",
            "volVectorField" if name == "U" else "volScalarField",
        )
    command(case, "checkMesh", "-allGeometry", "-allTopology")
    log = (case / "log.checkMesh").read_text()
    if "Mesh OK." not in log or "Failed " in log or log.count("(1 1 0)") < 2:
        raise RuntimeError("mesh rejected: " + str(case))


def solve(case):
    from .reduce import summarise

    if "Mesh OK." not in (case / "log.checkMesh").read_text():
        raise ValueError("no mesh clearance")
    command(case, "simpleFoam")
    return summarise(case)


if __name__ == "__main__":
    import argparse

    from .mesh import LEVELS

    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("level", choices=LEVELS)
    parser.add_argument("alpha", type=float)
    parser.add_argument("steps", type=int)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.name) or args.steps < 1:
        parser.error("invalid run name or iteration count")
    case = Path("runs") / args.name
    prepare(case, args.level, args.alpha, args.steps)
    print(solve(case))
