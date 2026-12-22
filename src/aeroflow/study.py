"""A bounded verification matrix and one-factor-at-a-time startup experiments."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

from .foil import diagnostics, fields, foil, profile
from .solver import simulate
from .verify import measure, problem


def time_errors():
    # On a square MAC grid this exact vortex mode survives the projection.
    errors = []
    for dt in (0.04, 0.02, 0.01):
        c = problem("vortex", 32, dt)
        r = simulate(c)
        assert c.dt == dt
        h = 2 * np.pi / 32
        e = np.exp(-8 * c.nu * np.sin(h / 2) ** 2 / h**2)
        errors.append(float(np.max(abs(r["u"] - e * c.u))))
    return errors


def record(folder, params, backend=simulate):
    c = foil(**params)
    r = backend(c)
    u, v, omega = fields(c, r)
    summary = dict(**diagnostics(c, r), seconds=r["seconds"], parameters=params)
    if len(r.get("history", [])):
        summary.update(
            sample_max_cfl=r["history"][:, 4].max(), sample_max_div=r["history"][:, 5].max()
        )
    arrays = dict(
        x=c.x,
        y=c.y,
        uc=u,
        vc=v,
        omega=omega,
        cp=profile(c, r),
        mu=c.mu,
        mv=c.mv,
        **{k: v for k, v in r.items() if isinstance(v, np.ndarray)},
    )
    if not all(np.isfinite(z).all() for z in arrays.values()):
        raise ValueError("nonfinite snapshot")
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / "flow.npz", **arrays)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


CHANGES = {
    "base": {},
    "coarse": dict(n=32),
    "fine": dict(n=72),
    "dt2": dict(dt=0.000625),
    "dt4": dict(dt=0.0003125),
    "far": dict(far=2.0),
    "penalty": dict(eta=0.00125),
    "wake": dict(end=8.0),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("cases/foil.toml"))
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    args.folder.mkdir(parents=True, exist_ok=False)
    checks = [
        measure(name, n, dt=dt)
        for name, dt, ns in [
            ("vortex", 0.005, (16, 32, 64)),
            ("channel", 0.002, (16, 32)),
            ("cavity", 0.008, (32,)),
        ]
        for n in ns
    ]
    for check in checks:
        if (
            check["div_inf"] > 1e-9
            or check["error"] > dict(vortex=0.002, channel=0.005, cavity=0.025)[check["case"]]
        ):
            raise ValueError(check)
    summary = dict(verification=checks, temporal=time_errors(), foil={})
    for name, changes in CHANGES.items():
        if name != "base" and not args.matrix:
            continue
        summary["foil"][name] = row = record(args.folder / name, cfg | changes)
        print(name, row, flush=True)
    (args.folder / "study.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
