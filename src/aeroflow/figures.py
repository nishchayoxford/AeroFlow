"""Static figures. Keep engineering and numerical evidence on separate axes."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .geometry import thickness
from .solver import mid

BLUE = "#006888"
RED = "#bd4529"
NAVY = "#12314a"
GOLD = "#efa441"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.titlecolor": NAVY,
        "axes.labelcolor": NAVY,
        "text.color": NAVY,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def save(fig, folder, name):
    fig.savefig(folder / (name + ".png"), dpi=185, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(
        folder / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.12,
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def flow_plot(path, out):
    z = np.load(path)
    x = mid(z["x"])
    y = mid(z["y"])
    t, cl, cd, slip, cfl, div = z["history"].T
    fig = plt.figure(figsize=(10.2, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.4, 1])
    ax = fig.add_subplot(gs[0, :])
    mask = (abs(y[:, None]) <= thickness(x)) & (x > 0) & (x < 1)
    art = ax.contourf(
        x,
        y,
        np.ma.array(z["omega"], mask=mask),
        levels=np.linspace(-12, 12, 81),
        extend="both",
        cmap="RdBu_r",
        corner_mask=False,
    )
    xx = np.linspace(0, 1, 600)
    ax.fill_between(xx, -thickness(xx), thickness(xx), color=NAVY)
    ax.set(xlim=(-0.3, 3.3), ylim=(-0.44, 0.92), aspect="equal", xlabel="x / c", ylabel="y / c")
    ax.set_title(f"A    Spanwise vorticity  ·  tU∞/c = {t[-1]:g}  ·  Re = 1,000")
    fig.colorbar(art, ax=ax, shrink=0.84, label=r"$\omega_z c/U_\infty$")
    ax = fig.add_subplot(gs[1, 0])
    use = t >= min(0.1, t[-1] * 0.2)
    ax.plot(t[use], cl[use], color=BLUE, label="Lift")
    ax.plot(t[use], cd[use], color=RED, label="Drag")
    ax.set(xlabel="tU∞ / c", ylabel="Reaction coefficient")
    ax.set_title("B    Penalisation reaction")
    ax.grid(alpha=0.16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    ax = fig.add_subplot(gs[1, 1])
    xx, up, dn = z["cp"].T
    ax.plot(xx, up, color=BLUE, label="Upper")
    ax.plot(xx, dn, color=RED, label="Lower")
    ax.invert_yaxis()
    ax.set(xlabel="x / c", ylabel=r"$C_p$")
    ax.set_title("C    Pressure two grid steps off the foil")
    ax.grid(alpha=0.16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    save(fig, out, "wake")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    source, out = args.source, args.out
    out.mkdir(exist_ok=False, parents=True)
    study = json.loads((source / "study.json").read_text())
    for key, row in study["foil"].items():
        z = np.load(source / key / "flow.npz")
        h = z["history"]
        if not np.all(np.diff(h[:, 0]) > 0) or h[-1, 0] != row["t"]:
            raise ValueError(key)
        div = np.diff(z["u"]) / np.diff(z["x"]) + np.diff(z["v"], axis=0) / np.diff(z["y"])[:, None]
        if abs(div).max() > 1e-9:
            raise ValueError("continuity")
    shutil.copyfile(source / "study.json", out / "study.json")
    flow_plot(source / "wake/flow.npz", out)
    wake = np.load(source / "wake/flow.npz")
    np.savetxt(
        out / "wake.csv",
        wake["history"],
        delimiter=",",
        header="t,cl_reaction,cd_reaction,slip,cfl_bound,max_div",
        comments="",
    )
    np.savetxt(
        out / "cp.csv",
        wake["cp"],
        delimiter=",",
        header="x,cp_upper_offset,cp_lower_offset",
        comments="",
    )
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
    for ax, values, x, title in zip(
        axs[:2],
        [[r["error"] for r in study["verification"] if r["case"] == "vortex"], study["temporal"]],
        [np.array([16, 32, 64]), np.array([25, 50, 100])],
        ["A    Spatial refinement", "B    Time refinement"],
    ):
        ax.loglog(x, values, "o-", color=BLUE)
        ax.loglog(x, 1.5 * values[0] * (x[0] / x) ** 2, "--", color=RED)
        ax.set_xticks(x, [str(i) for i in x])
        ax.minorticks_off()
        ax.set_title(title)
        ax.grid(alpha=0.2)
    axs[0].set(xlabel="Cells per side", ylabel="Vortex velocity RMS error")
    axs[1].set(xlabel="Steps per second", ylabel="Discrete mode max error")
    ax = axs[2]
    grid = [study["foil"][k] for k in ("coarse", "base", "fine")]
    ax.plot([r["parameters"]["n"] for r in grid], [r["cd"] for r in grid], "o-", color=RED)
    ax.set(xlabel="Core cells per chord", ylabel="Drag reaction at t = 1")
    ax.set_title("C    Immersed foil")
    ax.grid(alpha=0.2)
    save(fig, out, "verification")


if __name__ == "__main__":
    main()
