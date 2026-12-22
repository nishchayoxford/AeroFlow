"""Fresh process per mode. CLI also runs on Colab Linux; no implicit GPU fallback."""

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

MODES = {
    "python": (1, None),
    "serial": (1, "build-serial/libaero.so"),
    "omp1": (1, "build/libaero.so"),
    "omp4": (4, "build/libaero.so"),
    "cuda": (1, "build/libaero_cuda.so"),
}


def worker(mode, options, config, folder):
    import numpy as np

    from .foil import diagnostics, foil
    from .native import advance
    from .solver import simulate

    solve = simulate if mode == "python" else advance
    c = foil(**(config | {"stride": -1}))
    warm = foil(**(config | {"stride": -1, "end": 5 * c.dt}))
    solve(warm)
    samples = []
    ref = folder / "reference.npz"
    for _ in range(options.repeat):
        start = time.perf_counter()
        result = solve(c)
        call = time.perf_counter() - start
        stats = diagnostics(c, result)
        if stats["div_inf"] > 1e-9 or stats["residual_inf"] > 1e-6:
            raise ArithmeticError(stats)
        if not ref.exists():
            if mode != "python":
                raise ValueError("Python baseline missing")
            np.savez(ref, **{k: result[k] for k in ("u", "v", "p")})
        with np.load(ref) as f:
            errors = {k: float(abs(result[k] - f[k]).max()) for k in f.files}
        if max(errors.values()) > 2e-8:
            raise ArithmeticError(errors)
        seconds = result["seconds"]
        samples.append(
            dict(
                **stats,
                seconds=seconds,
                ms_per_step=seconds * 1000 / c.steps,
                advance_wall_s=call,
                max_abs_vs_python=errors,
                device_array_bytes=result.get("device_bytes", 0),
                projection_s=result["pressure_seconds"] if mode != "cuda" else None,
            )
        )
    return dict(
        mode=mode,
        threads=MODES[mode][0],
        runs=samples,
        median_s=statistics.median(r["seconds"] for r in samples),
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--config", type=Path, default=Path("cases/foil.toml"))
    p.add_argument(
        "--modes", nargs="+", choices=MODES, default=["python", "serial", "omp1", "omp4"]
    )
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--worker", choices=MODES)
    args = p.parse_args()
    config = tomllib.loads(args.config.read_text())
    if args.repeat < 1 or args.modes[0] != "python":
        p.error("need a Python baseline and positive repeat count")
    if args.worker:
        print(json.dumps(worker(args.worker, args, config, args.output), allow_nan=False))
        return
    import numpy
    import scipy

    cpu = next(
        (
            s.split(":")[-1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in s
        ),
        platform.machine(),
    )
    report = dict(
        cpu=cpu,
        os=platform.system() + " " + platform.release(),
        python=platform.python_version(),
        numpy=numpy.__version__,
        scipy=scipy.__version__,
        parameters=config,
        workers=[],
    )
    if "cuda" in args.modes:
        report["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
            text=True,
        ).strip()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        for mode in args.modes:
            count, lib = MODES[mode]
            env = dict(
                os.environ,
                OMP_NUM_THREADS=str(count),
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OMP_DYNAMIC="FALSE",
            )
            if lib:
                env["AEROFLOW_LIB"] = lib
            start = time.perf_counter()
            command = [
                sys.executable,
                "-m",
                "aeroflow.benchmark",
                tmp,
                "--worker",
                mode,
                "--config",
                str(args.config),
                "--repeat",
                str(args.repeat),
            ]
            data = json.loads(subprocess.check_output(command, env=env, text=True))
            data["process_wall_s"] = time.perf_counter() - start
            report["workers"].append(data)
            print(mode, data["median_s"], flush=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
