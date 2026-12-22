"""Recompute within-machine benchmarks from raw JSON, never an inferred GPU run."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from aeroflow.foil import foil


def audit(report):
    """Check timing identities and reported error norms, not unavailable device fields."""
    c = foil(**report["parameters"])
    nx, ny = len(c.dx), len(c.dy)
    scalars = nx + ny + 4 * ((nx + 1) * ny + (ny + 1) * nx) + 2 * (nx**2 + ny**2) + 3 * nx * ny
    workers = report["workers"]
    if not workers or workers[0]["mode"] != "python":
        raise ValueError("Missing Python baseline")
    reference = workers[0]["runs"][0]
    summary = {}
    for worker in workers:
        mode, runs = worker["mode"], worker["runs"]
        threads = {"python": 1, "serial": 1, "omp1": 1, "omp4": 4, "cuda": 1}
        if mode in summary or threads.get(mode) != worker["threads"] or not runs:
            raise ValueError("Unknown, duplicate or incorrectly threaded mode")
        if mode == "cuda" and not report.get("gpu"):
            raise ValueError("Missing accelerator identity")
        if len(runs) != len(workers[0]["runs"]) or worker["peak_kib"] <= 0:
            raise ValueError("Incomplete batch")
        differences = []
        for r in runs:
            err = r["max_abs_vs_python"]
            if set(err) != {"u", "v", "p"} or not all(
                math.isfinite(e) and 0 <= e <= 2e-8 for e in err.values()
            ):
                raise ValueError("Field mismatch")
            differences.extend(err.values())
            if not all(math.isfinite(v) for v in r.values() if isinstance(v, (float, int))):
                raise ValueError("Non-finite sample")
            target = (nx, ny, c.steps, c.dt, c.eta)
            if tuple(
                r[k] for k in ("nx", "ny", "steps", "dt", "eta")
            ) != target or not math.isclose(r["t"], c.steps * c.dt):
                raise ValueError("Different numerical settings")
            if r["device_array_bytes"] != (8 * scalars if mode == "cuda" else 0):
                raise ValueError("Unexpected device state size")
            if not (
                0 < r["seconds"] <= r["advance_wall_s"]
                and math.isclose(r["ms_per_step"], 1000 * r["seconds"] / c.steps)
            ):
                raise ValueError("Clock mismatch")
            for key, limit in [
                ("div_inf", 1e-9),
                ("residual_inf", 1e-6),
                ("net_flux", 1e-9),
                ("cfl", 0.55),
            ]:
                if not 0 <= r[key] <= limit:
                    raise ValueError(key)
            for key in ("cl", "cd", "slip"):
                if abs(r[key] - reference[key]) > 2e-8:
                    raise ValueError("Inconsistent load or slip")
        times = [r["seconds"] for r in runs]
        if not math.isclose(median(times), worker["median_s"]) or not worker[
            "process_wall_s"
        ] >= sum(times):
            raise ValueError("Inconsistent worker summary")
        summary[mode] = {
            "seconds": median(times),
            "advance_wall_s": median(r["advance_wall_s"] for r in runs),
            "max_field_error": max(differences),
            "repeat": len(times),
        }
    return summary


def plot(cpu, colab, out):
    from aeroflow.figures import BLUE, NAVY, RED, plt, save

    if cpu["parameters"] != colab["parameters"]:
        raise ValueError("Different test cases")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.55), layout="constrained")
    names = {
        "python": "Python",
        "serial": "C++ serial",
        "omp1": "C++ · 1 thread",
        "omp4": "C++ · 4 threads",
        "cuda": "CUDA · T4",
    }
    for ax, data, title in zip(
        axes, (cpu, colab), ("A    Local · Ryzen 9 8945HS", "B    Colab · Xeon and Tesla T4")
    ):
        summary = audit(data)
        for i, worker in enumerate(data["workers"]):
            k = worker["mode"]
            times = [r["advance_wall_s"] for r in worker["runs"]]
            y = summary[k]["advance_wall_s"]
            ax.barh(i, y, height=0.48, color=RED if k == "cuda" else BLUE, alpha=0.84)
            ax.scatter(times, [i] * len(times), color=NAVY, s=22, ec="white", lw=0.6, zorder=3)
            ax.text(
                max(times) + 0.025 * max(t["advance_wall_s"] for t in data["workers"][0]["runs"]),
                i,
                f"{y:.3f}",
                va="center",
                fontsize=9,
            )
        ax.set_yticks(range(len(summary)), [names[k] for k in summary])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.23 * max(t["advance_wall_s"] for w in data["workers"] for t in w["runs"]))
        ax.set_title(title, fontsize=11)
        ax.set_xlabel(f"Advance wall time (s) · median of {len(times)} runs")
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
    out.mkdir(exist_ok=True, parents=True)
    save(fig, out, "performance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=Path("results/numerics"))
    args = parser.parse_args()
    local, remote = [
        json.loads((args.source / f"{host}.json").read_text()) for host in ["cpu", "colab"]
    ]
    print("Local:", audit(local))
    print("Colab:", audit(remote))
    plot(local, remote, args.out)
