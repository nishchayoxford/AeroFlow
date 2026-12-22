"""C-grid diagnostics: flux streamlines, wall coordinates and measured force errors."""

import numpy as np

from aeroflow.figures import BLUE, NAVY, RED, plt, save

from .data import experiments
from .poly import SPAN
from .reduce import values


def streamfunction(m, n, w, owner, neighbour, flux):
    # psi_B - psi_A is the outward face flux per span on oriented edge A -> B.
    radial = neighbour - owner == 1
    q = np.full((m, n - 1), np.nan)
    q[owner[radial] // n, owner[radial] % n] = flux[radial]
    cut = (owner < w) & (owner + neighbour == n - 1)
    wake = np.full(w, np.nan)
    wake[owner[cut]] = flux[cut]
    if not np.isfinite(q).all() or not np.isfinite(wake).all():
        raise ValueError("C-grid incidence")
    psi = np.zeros((m + 1, n - 1))
    psi[0, : w - 1] = -np.cumsum(wake[:0:-1])[::-1]
    psi[0, n - w :] = psi[0, : w - 1][::-1]
    psi[1:] = psi[0] + np.cumsum(q, axis=0)
    return psi


def reversal(x, tau):
    i = np.flatnonzero((tau[:-1] > 0) & (tau[1:] <= 0))
    return x[i] - tau[i] * (x[i + 1] - x[i]) / (tau[i + 1] - tau[i])


def nodes(field, w, no_slip=False):
    """Cell to vertex display averages; share values across the downstream seam only."""
    q = np.pad(field, 1, mode="edge")
    q[0, 1 : w + 1] = field[0, : -w - 1 : -1]
    q[0, -w - 1 : -1] = field[0, w - 1 :: -1]
    f = 0.25 * (q[1:, 1:] + q[1:, :-1] + q[:-1, 1:] + q[:-1, :-1])
    if no_slip:
        f[0, w:-w] = 0
    return f


def polar(rows, out):
    ref = experiments()
    ref = ref[ref[:, 0] >= 0]
    good = [r for r in rows if r["settled"]]
    x, cl, cd, le, de = np.array(
        [[r[k] for k in ("alpha", "cl", "cd", "cl_exp", "cd_exp")] for r in good]
    ).T
    fig, axs = plt.subplots(2, 2, figsize=(10.3, 6.3), layout="constrained")
    for ax, truth, actual, title, label in zip(
        axs.flat[:3],
        [ref[:, 1], ref[:, 2], ref[:, 1] / ref[:, 2]],
        [cl, cd, cl / cd],
        ["A    Lift", "B    Drag · logarithmic scale", "C    Aerodynamic efficiency"],
        [r"$C_L$", r"$C_D$", r"$C_L/C_D$"],
    ):
        ax.plot(ref[:, 0], truth, "o-", ms=4, color=BLUE, lw=1.4, label="Ladson · 120 grit")
        ax.plot(x, actual, "s", mfc="none", mew=1.6, ms=8, color=RED, label="Settled SST")
        ax.set(xlabel="Incidence (deg)", ylabel=label, xlim=(-0.65, 20))
        ax.set_title(title)
        ax.grid(alpha=0.19)
    axs[0, 1].set_yscale("log")
    axs[0, 0].legend(loc="lower right", fontsize=9)
    ax = axs[1, 1]
    ax.axhline(0, c=NAVY, lw=0.8)
    ax.bar(np.arange(len(x)), 1e4 * (cd - de), color=RED, width=0.54)
    ax.set_xticks(np.arange(len(x)), [f"{t:.2f}°" for t in x])
    ax.set_ylabel(r"$(C_D-C_{D,exp})\,10^4$")
    ax.set_xlabel("Measured incidence")
    ax.set_title("D    Drag error · positive is overprediction")
    ax.grid(axis="y", alpha=0.19)
    save(fig, out, "performance")
    return x.tolist()


def exterior(a):
    return np.vstack((a[:, 0], a[-1, 1:], a[-2::-1, -1]))


def mesh_plot(z, out):
    from matplotlib.collections import LineCollection

    a = z["xy"]
    w = int(z["w"])
    body = a[0, w:-w]
    th = np.deg2rad(4.11)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.5), layout="constrained")
    for axis, step, limits, label in zip(
        ax,
        [8, 3, 1],
        [(-24, 25, -25, 25), (-0.1, 1.17, -0.54, 0.73), (-0.012, 0.038, -0.025, 0.025)],
        [
            "A    Far field · every 8th line",
            "B    C-grid · every 3rd line",
            "C    Nose · every line",
        ],
    ):
        for arr in [a, a.transpose(1, 0, 2)]:
            axis.add_collection(LineCollection(arr[::step], lw=0.34, colors="#8ca3ac"))
        axis.fill(*body.T, color=NAVY)
        axis.set_aspect("equal")
        axis.set_title(label)
        axis.set(xlim=limits[:2], ylim=limits[2:], xlabel="x / c", ylabel="y / c")
        axis.tick_params(labelsize=8)
    edge = exterior(a)
    normal = np.diff(edge, axis=0) @ [-np.sin(th), np.cos(th)]
    # This traversal is clockwise; the exterior lies to the left.
    segments = np.stack((edge[:-1], edge[1:]), axis=1)
    for mask, color, name in (
        (normal > 0, BLUE, "Velocity inlet"),
        (normal <= 0, RED, "Pressure outlet"),
    ):
        ax[0].add_collection(LineCollection(segments[mask], colors=color, lw=2.2, label=name))
    ax[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
    save(fig, out, "mesh")


def flow(case, z, row, out):
    a = z["xy"]
    w = int(z["w"])
    m, n = z["p"].shape
    wall = a[0, w:-w]
    poly = case / "constant/polyMesh"
    owners, neigh = [
        np.fromstring((poly / key).read_text().split("(")[1].split(")")[0], dtype=int, sep=" ")
        for key in ("owner", "neighbour")
    ]
    q = values(case / str(row["steps"]) / "phi") / SPAN
    psi = streamfunction(m, n, w, owners[: len(q)], neigh, q)
    # Cross-check path independence with the other set of interior faces.
    sel = neigh - owners[: len(q)] == n
    o = owners[: len(q)][sel]
    keep = (o % n > 0) & (o % n < n - 1)
    defect = (
        psi[o[keep] // n + 1, o[keep] % n - 1] - psi[o[keep] // n + 1, o[keep] % n] - q[sel][keep]
    )
    row["psi_defect_max"] = float(abs(defect).max())
    if row["psi_defect_max"] > 1.0e-5:
        raise ValueError(row["psi_defect_max"])
    fig, axs = plt.subplots(3, 1, figsize=(8.5, 9.5), layout="constrained")
    for ax, f, bounds, cmap, title, units in zip(
        axs,
        [np.linalg.norm(z["U"], axis=-1), 2 * z["p"], z["omega"]],
        [(0, 1.8), (-2, 1), (-24, 24)],
        ["viridis", "RdBu_r", "RdBu_r"],
        ["A    Speed and flux streamlines", "B    Pressure coefficient", "C    Spanwise vorticity"],
        [r"$|U|/U_\infty$", r"$C_p$", r"$\omega_z c/U_\infty$"],
    ):
        from matplotlib.colors import TwoSlopeNorm

        norm = None if bounds[0] >= 0 else TwoSlopeNorm(0, *bounds)
        art = ax.contourf(
            *np.moveaxis(a, -1, 0),
            nodes(f, w, ax is axs[0]),
            levels=np.linspace(*bounds, 73),
            norm=norm,
            cmap=cmap,
            extend="both",
        )
        if ax is axs[0]:
            ax.contour(
                a[:, 1:-1, 0],
                a[:, 1:-1, 1],
                psi,
                levels=np.arange(-0.8, 0.81, 0.05),
                colors="white",
                linewidths=0.58,
                linestyles="solid",
            )
        ax.fill(*wall.T, fc=NAVY, ec=NAVY)
        ax.set(xlim=(-0.18, 1.55), ylim=(-0.26, 0.37), aspect="equal", ylabel="y / c")
        ax.set_title(title + f"   ·   {row['alpha']:.2f}°")
        fig.colorbar(art, ax=ax, label=units, shrink=0.92)
    axs[-1].set_xlabel("x / c")
    save(fig, out, "fields")


def surface(cases, rows, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.5), layout="constrained")
    for z, r, color in zip(cases, rows, [BLUE, RED]):
        w = int(z["w"])
        wall = z["xy"][0, w:-w]
        x = (wall[1:, 0] + wall[:-1, 0]) / 2
        h = len(x) // 2
        r["upper_shear_reversals"] = reversal(x[h:], z["tau"][h:]).tolist()
        label = f"{r['alpha']:.2f}°"
        np.savetxt(
            out / f"wall-{r['alpha']:.2f}.csv",
            np.column_stack((x, (wall[1:, 1] + wall[:-1, 1]) / 2, z["cp"], z["yp"], z["tau"])),
            delimiter=",",
            header="x_c,y_c,cp,yplus,tau_t_over_rhoU2",
            comments="",
        )
        for ax, key, title, ylabel in zip(
            axes.flat,
            ["cp", "yp", "tau", "tau"],
            [
                "A    Surface pressure",
                "B    Wall resolution",
                "C    Signed shear · toward trailing edge",
                "D    Upper surface · trailing edge",
            ],
            [r"$C_p$", r"$y^+$", r"$\tau_t/(\rho U_\infty^2)$", r"$\tau_t/(\rho U_\infty^2)$"],
        ):
            ax.plot(x[h:], z[key][h:], color=color, lw=1.55, label=label + " upper")
            if ax is not axes[1, 1]:
                ax.plot(x[:h], z[key][:h], color=color, ls="--", lw=1.25, label=label + " lower")
            ax.set(xlabel="x / c", ylabel=ylabel)
            ax.set_title(title)
            ax.grid(alpha=0.18)
    axes[0, 0].invert_yaxis()
    axes[0, 0].legend(ncol=2, loc="upper right", fontsize=8)
    axes[1, 1].set(xlim=(0.7, 1.0), ylim=(-0.0007, 0.002))
    axes[1, 1].axhline(0, c=NAVY, lw=0.9)
    save(fig, out, "surface")
