"""Run a declared campaign sequentially or reduce existing runs without solving."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np

from .case import prepare, solve
from .data import ROOT, experiments
from .plots import BLUE, RED, flow, mesh_plot, plt, polar, save, surface
from .reduce import loads
from .restart import transient

CFG = tomllib.loads((ROOT / "cases/engineering.toml").read_text())


def check(name, row):
    if [row[k] for k in ("level", "alpha", "steps")] != CFG["steady"][name]:
        raise ValueError(name + " inputs differ")


def run(folder):
    folder.mkdir(exist_ok=False, parents=True)
    for key, (level, alpha, n) in CFG["steady"].items():
        case = folder / key
        prepare(case, level, alpha, n)
        print(solve(case), flush=True)
    t = CFG["transient"]
    print(transient(folder / t["source"], folder / t["name"], t["steps"], t["dt"]))


def analyse(folder, out):
    rows = {}
    samples = {}
    ref = experiments()
    for key in CFG["steady"]:
        path = folder / key
        row = json.loads((path / "summary.json").read_text())
        check(key, row)
        sample = dict(np.load(path / "snapshot.npz"))
        hist = loads(path)
        np.testing.assert_array_equal(hist, sample["history"])
        np.testing.assert_array_equal(hist[-1], [row["steps"], row["cl"], row["cd"]])
        if not all(np.isfinite(v).all() for v in sample.values()):
            raise ValueError("nonfinite field")
        np.testing.assert_array_equal(
            ref[ref[:, 0] == row["alpha"], 1:], [[row["cl_exp"], row["cd_exp"]]]
        )
        np.testing.assert_allclose(
            np.ptp(hist[-100:, 1:], axis=0), [row["cl_range"], row["cd_range"]]
        )
        if row["settled"]:
            row.update(
                ld=row["cl"] / row["cd"],
                ld_exp=row["cl_exp"] / row["cd_exp"],
                cd_percent=100 * row["cd_error"] / row["cd_exp"],
            )
        else:
            for field in ["cd_error", "cl_error"]:
                row.pop(field)
        rows[key] = row
        samples[key] = sample
    t = CFG["transient"]
    ur = folder / t["name"]
    restart = json.loads((ur / "summary.json").read_text())
    uh = loads(ur)
    if (
        restart["dt"] != t["dt"]
        or restart["steps"] != t["steps"]
        or restart["donor_steps"] != rows[t["source"]]["steps"]
    ):
        raise ValueError("restart mismatch")
    np.testing.assert_allclose(uh[:, 0], t["dt"] * np.arange(1, t["steps"] + 1))
    out.mkdir(exist_ok=False, parents=True)
    medium = [r for r in rows.values() if r["level"] == "medium"]
    scored = polar(medium, out)
    surface([samples[k] for k in ("sst4", "sst15")], [rows[k] for k in ("sst4", "sst15")], out)
    mesh_plot(samples["sst4"], out)
    flow(folder / "sst15", samples["sst15"], rows["sst15"], out)
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6), layout="constrained")
    for ax, h, title, xlab in zip(
        axs,
        [samples[t["source"]]["history"], uh],
        ["A    Steady iteration · not physical time", "B    URANS restart · not a developed mean"],
        ["SIMPLE iteration", "Time since restart · tU∞ / c"],
    ):
        if ax is axs[0]:
            h = h[-500:]
        ax.plot(h[:, 0], h[:, 1], label="Lift", color=BLUE)
        ax.plot(h[:, 0], h[:, 2], label="Drag", color=RED)
        ax.set(xlabel=xlab, ylabel="Force coefficient")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.16)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    save(fig, out, "stall")
    np.savetxt(out / "restart.csv", uh, header="t,cl,cd", comments="", delimiter=",")
    accepted = [r for r in medium if r["settled"]]
    header = "alpha,cl,cd,cl_exp,cd_exp,cl_error,cd_error,cd_percent,ld,ld_exp"
    np.savetxt(
        out / "validation.csv",
        [[r[k] for k in header.split(",")] for r in accepted],
        header=header,
        comments="",
        delimiter=",",
    )
    mae = {k: float(np.mean([abs(r[k + "_error"]) for r in accepted])) for k in ["cl", "cd"]}
    (out / "study.json").write_text(
        json.dumps(
            dict(steady=rows, restart=restart, scored=scored, mean_abs_error=mae),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print("Scored angles", scored, "MAE", mae)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--run", action="store_true")
    a = p.parse_args()
    if a.run:
        run(a.folder)
    analyse(a.folder, a.out)
