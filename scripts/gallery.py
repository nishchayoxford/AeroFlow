"""README illustrations from the two OpenFOAM runs, MAC study and T4 trace summary."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle

from aeroflow.figures import BLUE, NAVY, RED, plt
from aeroflow.geometry import thickness
from aeroflow.solver import mid
from engineering.plots import nodes, streamfunction
from engineering.poly import SPAN
from engineering.reduce import values
from scripts.compare import triangles

NIGHT = "#061426"
AQUA = "#54e0d7"
PAPER = "#eef9ff"
MUTED = "#aac5de"
SUN = "#ffb968"
RESULTS = Path("results")


def output(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def streamline(case, z):
    poly = case / "constant/polyMesh"
    owner, neigh = [
        np.fromstring((poly / key).read_text().split("(")[1].split(")")[0], dtype=int, sep=" ")
        for key in ("owner", "neighbour")
    ]
    row = json.loads((case / "summary.json").read_text())
    if row["alpha"] != 15.27 or not row["settled"] or row["cells"] != z["p"].size:
        raise ValueError("Expected the settled medium 15.27 degree case")
    q = values(case / str(row["steps"]) / "phi") / SPAN
    m, n = z["p"].shape
    owner = owner[: len(q)]
    psi = streamfunction(m, n, int(z["w"]), owner, neigh, q)
    sel = (neigh - owner == n) & (owner % n > 0) & (owner % n < n - 1)
    i, j = divmod(owner[sel], n)
    np.testing.assert_allclose(psi[i + 1, j - 1] - psi[i + 1, j], q[sel], atol=1e-5, rtol=0)
    return psi


def cover(case, out):
    z = np.load(case / "snapshot.npz")
    psi = streamline(case, z)
    xy = z["xy"]
    w = int(z["w"])
    speed = nodes(np.linalg.norm(z["U"], axis=-1), w, no_slip=True)
    cmap = LinearSegmentedColormap.from_list(
        "flight",
        [
            (0, "#041025"),
            (0.29, "#091e40"),
            (0.46, "#123878"),
            (0.55, "#07539d"),
            (0.61, "#0385ae"),
            (0.69, "#19cfce"),
            (0.80, "#adf9ca"),
            (0.91, "#ffd47c"),
            (1, "#ff7854"),
        ],
    )
    fig = plt.figure(figsize=(12, 4), facecolor=NIGHT)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.contourf(
        *np.moveaxis(xy, -1, 0), speed, levels=np.linspace(0, 1.95, 150), cmap=cmap, extend="both"
    )
    for step, weight, opacity in ((0.021, 0.40, 0.46), (0.105, 0.75, 0.42)):
        ax.contour(
            xy[:, 1:-1, 0],
            xy[:, 1:-1, 1],
            psi,
            levels=np.arange(-50, 51) * step,
            linewidths=weight,
            colors="white",
            linestyles="solid",
            alpha=opacity,
        )
    ax.fill(*xy[0, w:-w].T, fc=PAPER, ec="#bafaff", lw=0.65, zorder=4)
    ax.set(xlim=(-1.14, 1.38), ylim=(-0.355, 0.485), aspect="equal")
    # Fade only the illustration's text margin; the calibrated panels appear in the report.
    wash = np.ones((2, 800, 4))
    wash[:, :, :3] = to_rgb(NIGHT)
    t = np.clip((np.linspace(0, 1, 800) - 0.12) / 0.355, 0, 1)
    wash[:, :, 3] = 1 - t * t * (3 - 2 * t)
    ax.imshow(wash, extent=(-1.14, 1.38, -0.355, 0.485), aspect="equal", zorder=5)

    def label(y, s, size, colour, weight="normal", family="DejaVu Sans"):
        fig.text(
            0.044, y, s, fontsize=size, color=colour, weight=weight, family=family, va="center"
        )

    label(
        0.817, "NACA 0012    /    COMPUTATIONAL AERODYNAMICS", 10, AQUA, "bold", "DejaVu Sans Mono"
    )
    label(0.595, "AeroFlow", 49, PAPER, "bold")
    label(0.391, "Incompressible flow solvers", 15, PAPER)
    label(0.304, "and wind-tunnel validation", 15, PAPER)
    label(0.111, "SST    /    15.27°    /    Re 6,000,000", 10, MUTED, "normal", "DejaVu Sans Mono")
    output(fig, out, "cover")


def meshes(base, out):
    mac = np.load(base / "flow.npz")
    ref = np.load("runs/laminar-fields.npz")
    tri = triangles(Path("runs/laminar/constant/polyMesh"), np.column_stack((ref["x"], ref["y"])))
    x, y = mac["x"], mac["y"]
    if tri.shape[0] != 7284 or (len(x), len(y)) != (154, 93):
        raise ValueError("Unexpected grids")
    xx = np.linspace(0, 1, 1001) ** 2
    fig = plt.figure(figsize=(12, 6.35), facecolor=NIGHT)
    for col in range(2):
        left = 0.026 + 0.49 * col
        fig.text(
            left,
            0.934,
            ["01   /   Wall-fitted prisms", "02–04   /   Staggered Cartesian"][col],
            size=15,
            weight="bold",
            color=PAPER,
        )
        fig.text(
            left,
            0.878,
            ["OpenFOAM     ·     7,284 cells", "MAC     ·     153 × 92 pressure cells"][col],
            color=MUTED,
            size=11,
        )
        for detail, (low, high, half) in enumerate([(-4, 9, 5), (-0.065, 0.24, 0.085)]):
            if detail:
                box = (left, 0.095, 0.458, 0.46)
            else:
                box = (left, 0.596, 0.188, 0.265)
            ax = fig.add_axes(box, facecolor="#0a2038")
            for spine in ax.spines.values():
                spine.set_color("#345370")
            ax.set(xlim=(low, high), ylim=(-half, half), xticks=[], yticks=[], aspect="equal")
            if col == 0:
                ax.add_collection(
                    LineCollection(
                        np.concatenate((tri, tri[:, :1]), axis=1),
                        color="#62c4e3",
                        lw=0.37 if detail else 0.19,
                        alpha=0.75 if detail else 0.42,
                    )
                )
            else:
                ax.vlines(x, -half, half, color="#4688ab", lw=0.56 if detail else 0.22)
                ax.hlines(y, low, high, color="#4688ab", lw=0.56 if detail else 0.22)
                if detail:
                    for xs, ys, name, color, symbol in [
                        (x, mid(y), "mu", AQUA, "o"),
                        (mid(x), y, "mv", SUN, "s"),
                    ]:
                        j, i = np.where(mac[name] > 0)
                        ax.scatter(
                            xs[i], ys[j], color=color, marker=symbol, s=9, linewidths=0, zorder=4
                        )
            ax.plot(xx, thickness(xx), c=PAPER, lw=1.15)
            ax.plot(xx, -thickness(xx), c=PAPER, lw=1.15)
            if not detail:
                ax.add_patch(
                    Rectangle(
                        (-0.065, -0.085), 0.305, 0.17, fill=False, edgecolor=SUN, lw=1.8, zorder=5
                    )
                )
                fig.text(
                    left + 0.21,
                    0.794,
                    "Full domain  /  x, y in chords",
                    size=10.7,
                    color=PAPER,
                    weight="bold",
                )
                fig.text(left + 0.21, 0.734, "[−4, 9]  ×  [−5, 5]", size=11, color=MUTED)
                fig.text(left + 0.21, 0.641, "Nose detail below", size=11, color=SUN)
            else:
                ax.plot([-0.05, 0], [-0.066, -0.066], color=PAPER, lw=1.75)
                ax.text(
                    -0.025,
                    -0.059,
                    "0.05 c",
                    color=PAPER,
                    size=9,
                    ha="center",
                    bbox=dict(facecolor=NIGHT, edgecolor="none", pad=1.5),
                )
        if not col:
            fig.text(
                left, 0.036, "No-slip surface  /  native triangular faces", color=MUTED, size=11
            )
        else:
            fig.text(left, 0.036, "●  u faces", color=AQUA, size=11)
            fig.text(left + 0.103, 0.036, "■  v faces", color=SUN, size=11)
            fig.text(left + 0.205, 0.036, "Nonzero solid fraction", color=MUTED, size=11)
    output(fig, out, "grids")


def cgrid(case, out):
    grid = np.load(case / "snapshot.npz")
    a = grid["xy"]
    w = int(grid["w"])
    wall = a[0, w:-w]
    if a.shape != (94, 501, 2) or w != 90:
        raise ValueError("Medium C-grid required")
    fig = plt.figure(figsize=(12, 6.85), facecolor=NIGHT)
    fig.text(0.028, 0.939, "C-grid   /   46,500 cells", weight="bold", size=16, color=PAPER)
    fig.text(
        0.97, 0.942, "SST     ·     15.27°     ·     NACA 0012", size=11, ha="right", color=MUTED
    )
    views = [(-0.085, 1.15, 0.124), (-0.018, 0.027, 0.0109), (0.946, 1.034, 0.0213)]
    for i, (left, right, half) in enumerate(views):
        x0 = [0.028, 0.028, 0.514][i]
        ax = fig.add_axes(
            [x0, 0.55 if i == 0 else 0.037, 0.944 if i == 0 else 0.458, 0.34 if i == 0 else 0.39],
            facecolor="#092137",
        )
        for spine in ax.spines.values():
            spine.set_color("#2e5266")
        ax.set(xlim=(left, right), ylim=(-half, half), aspect="equal", xticks=[], yticks=[])
        for lines, step, colour in [(a, 2, AQUA), (a.transpose(1, 0, 2), 3, "#66a4f9")]:
            ax.add_collection(
                LineCollection(
                    lines[:: step if i == 0 else 1],
                    linewidths=0.36 if i == 0 else 0.48,
                    colors=colour,
                    alpha=0.73 if i else 0.59,
                )
            )
        ax.fill(*wall.T, fc=NIGHT, ec=PAPER, lw=1, zorder=3)
        if i == 0:
            for lo, hi, h in views[1:]:
                ax.add_patch(
                    Rectangle(
                        (lo, -h), hi - lo, 2 * h, fill=False, edgecolor=SUN, lw=1.25, zorder=5
                    )
                )
        else:
            fig.text(
                x0,
                0.47,
                ["", "Leading edge   /   wall spacing", "Trailing edge   /   joined wake cut"][i],
                weight="bold",
                size=12,
                color=SUN,
            )
            scale = [None, 0.005, 0.01][i]
            fig.text(x0 + 0.458, 0.47, f"Bar: {scale:g} c", size=10.5, ha="right", color=PAPER)
            ax.plot(
                [right - 0.04 * (right - left) - scale, right - 0.04 * (right - left)],
                [-half * 0.84] * 2,
                color="white",
                lw=2,
                zorder=5,
            )
    output(fig, out, "cgrid")


def loads(out):
    fitted = np.loadtxt(RESULTS / "laminar/forces.csv", delimiter=",", skiprows=1)
    mac = np.loadtxt(RESULTS / "numerics/wake.csv", delimiter=",", skiprows=1)
    row = json.loads((RESULTS / "numerics/study.json").read_text())["foil"]["base"]
    np.testing.assert_allclose(mac[mac[:, 0] == 1, 1:3].ravel(), [row["cl"], row["cd"]])
    fig, axs = plt.subplots(1, 2, figsize=(12, 3.35), layout="constrained")
    for i, ax in enumerate(axs, 1):
        for a, title, color, ls in [(fitted, "OpenFOAM", BLUE, "-"), (mac, "MAC", RED, "--")]:
            b = a[(a[:, 0] >= 0.1) & (a[:, 0] <= 1)]
            ax.plot(b[:, 0], b[:, i], color=color, lw=2.1, ls=ls, label=title)
            ax.plot(1, b[-1, i], "o", color=color, ms=6)
            ax.text(
                1.024,
                b[-1, i],
                f"{b[-1, i]:.4f}",
                va="center",
                color=color,
                size=10.5,
                weight="bold",
            )
        ax.set(
            xlim=(0.085, 1.182),
            xlabel=r"Chord transits  $tU_\infty/c$",
            xticks=[0.1, 0.25, 0.5, 0.75, 1],
        )
        ax.set_title(
            ["Lift coefficient", "$C_L$   /   Lift", "$C_D$   /   Drag"][i],
            color=NAVY,
            weight="bold",
            loc="left",
            pad=12,
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.24)
        ax.legend(
            frameon=False,
            loc="upper left" if i == 1 else "upper right",
            bbox_to_anchor=(0.095, 1) if i == 1 else (1, 1),
        )
    output(fig, out, "startup")


def kernels(out):
    p = json.loads((RESULTS / "numerics/profile.json").read_text())
    ks = p["kernels"]
    keys = ["predict", "project", "rhs", "diagonal"]
    grouped = [sum(v["duration_ns"] for k, v in ks.items() if "dgemm" in k)] + [
        ks[k]["duration_ns"] for k in keys
    ]
    if sum(grouped) != p["kernel_ns"] or p["workload"] != "test_foil_parity":
        raise ValueError("Trace mismatch")
    shares = 100 * np.array(grouped) / p["kernel_ns"]
    colors = [AQUA, "#ffb765", "#b199ff", "#58affb", "#ff748a"]
    fig = plt.figure(figsize=(12, 2.65), facecolor=NIGHT)
    fig.text(
        0.035,
        0.809,
        f"Tesla T4   /   {p['steps']} steps   ·   {p['kernel_count']:,} kernel launches",
        color=PAPER,
        size=15,
        weight="bold",
    )
    fig.text(
        0.965,
        0.81,
        f"{p['kernel_ns'] / 1e6:.2f} ms summed kernel time",
        ha="right",
        color=MUTED,
        size=12,
    )
    ax = fig.add_axes([0.035, 0.56, 0.93, 0.122])
    ax.set_axis_off()
    ax.set(xlim=(0, 100), ylim=(0, 1))
    for i, (v, lab, c) in enumerate(
        zip(
            shares,
            ["Pressure GEMMs", "Predictor", "Projection", "Divergence", "Mode scaling"],
            colors,
            strict=True,
        )
    ):
        ax.barh(0.5, v, left=shares[:i].sum(), height=1, color=c, edgecolor=NIGHT, lw=0.4)
        x = 0.035 + 0.193 * i
        fig.text(x, 0.273, f"{v:.2f}%", color=c, size=18, weight="bold")
        fig.text(x, 0.123, lab, color=PAPER, size=11.3)
    output(fig, out, "kernels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=Path("runs/a/base"))
    parser.add_argument("--sst", type=Path, default=Path("runs/sst15"))
    parser.add_argument("--compact", action="store_true", help="Only plots that use tracked data")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    kernels(args.out)
    loads(args.out)
    if not args.compact:
        cover(args.sst, args.out)
        meshes(args.base, args.out)
        cgrid(args.sst, args.out)
