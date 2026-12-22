"""Generate the editable workflow diagrams used on the project front page."""

import argparse
from html import escape
from pathlib import Path

INK = "#071527"
ICE = "#f3faff"
GREY = "#bfd0e1"
MINT = "#56e6c2"
GOLD = "#ffc26f"
BLUE = "#56cfff"

# Each node has one action and its implementation detail. Recheck loop edges when changing a solver.
CASES = {
    "restart": (
        "B   /   18.18° restart",
        "PIMPLE   +   SST",
        GOLD,
        "Next time step   ·   800 steps at 0.00025 s",
        [
            ("Donor fields", "SIMPLE endpoint", "Not settled"),
            ("New case", "Copy U, p and flux", "Turbulence fields"),
            ("Advance time", "PIMPLE coupling", "Transient SST"),
            ("Monitor", "Courant number", "Force history"),
            ("Stop at 0.2 s", "Diagnostic only", "No polar point"),
        ],
    ),
    "campaign": ("A   /   Verification and foil studies", "PYTHON   +   MAC", MINT, "", []),
    "openfoam": (
        "01   /   OpenFOAM",
        "LAMINAR REFERENCE",
        BLUE,
        "Next physical step   ·   1,000 steps to 1 s",
        [
            ("Fit the wall", "Gmsh prisms", "checkMesh"),
            ("Momentum", "Backward time", "No-slip foil"),
            ("Pressure", "PISO coupling", "Two correctors"),
            ("Update flux", "Correct U and p", "Surface forces"),
            ("Export at 1 s", "Lift and drag", "Cell fields"),
        ],
    ),
    "python": (
        "02   /   Python",
        "NUMPY   +   SCIPY",
        MINT,
        "Two stages per step   ·   then advance in time",
        [
            ("Build MAC grid", "Face masks", "Pressure bases"),
            ("Predict", "Flux divergence", "Viscosity + mask"),
            ("Solve pressure", "Basis transforms", "Scale each mode"),
            ("Project", "Correct faces", "Mean at stage 2"),
            ("Check solution", "Flux and slip", "Reaction loads"),
        ],
    ),
    "cpp": (
        "03   /   C++17",
        "OPENMP   +   OPENBLAS",
        BLUE,
        "Two stages per step   ·   reuse work arrays",
        [
            ("Pass buffers", "FP64 via ctypes", "Allocate scratch"),
            ("Update faces", "Shared stencil", "Serial or OpenMP"),
            ("Apply inverse", "Four DGEMMs", "Mode scaling"),
            ("Project", "Correct faces", "Mean at stage 2"),
            ("Check parity", "Compare fields", "Time CPU runs"),
        ],
    ),
    "cuda": (
        "04   /   CUDA",
        "TESLA T4   +   cuBLAS",
        GOLD,
        "Two stages per step   ·   fields stay on the GPU",
        [
            ("Copy to GPU", "State and bases", "Start event"),
            ("Launch kernels", "Predict velocity", "Build pressure RHS"),
            ("Solve on GPU", "Four DGEMMs", "Diagonal kernel"),
            ("Project", "Correct faces", "Mean at stage 2"),
            ("Synchronise", "Stop event", "Return fields"),
        ],
    ),
}


def chart(key):
    validation = key == "validation"
    if validation:
        title, tag, tone = "B   /   Wind-tunnel comparison", "OPENFOAM   +   LADSON", MINT
    else:
        title, tag, tone, loop, rows = CASES[key]
    height = 444 if key == "campaign" else 302 if validation else 236
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" viewBox="0 0 1120 {height}" font-family="DejaVu Sans,Arial,sans-serif">',
        f"<title>{escape(title)} · workflow</title>",
        '<defs><pattern id="grid" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M24 0H0V24" stroke="#14283a" stroke-width="1" fill="none"/></pattern></defs>',
        f'<rect width="1120" height="{height}" fill="{INK}"/><rect width="1120" height="{height}" fill="url(#grid)"/>',
    ]

    def text(x, y, s, size, colour, anchor="middle", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{colour}">{escape(s)}</text>'
        )

    def edge(a, b, line, tip, color=tone):
        parts.append(
            f'<g id="{a}-{b}" data-from="{a}" data-to="{b}"><path fill="none" stroke="{color}" stroke-width="2" d="{line}"/><path d="{tip}" fill="{color}"/></g>'
        )

    def node(name, x, y, labels, colour=tone):
        parts.append(
            f'<g id="{name}" data-x="{x}" data-y="{y}" data-width="190" data-height="102"><rect x="{x}" y="{y}" width="190" height="102" rx="9" stroke="#36526b" fill="#0d253a"/>'
        )
        text(x + 95, y + 30, labels[0], 19, colour, weight=700)
        for i, line in enumerate(labels[1:]):
            text(x + 95, y + 59 + i * 23, line, 16, ICE)
        parts.append("</g>")

    text(25, 37, title, 23, ICE, "start", 700)
    text(1095, 36, tag, 16, tone, "end", 700)
    ids = (
        ["start", "mesh", "solve", "gate"]
        if validation
        else ["start", "predict", "pressure", "update", "end"]
    )
    if key == "campaign":
        tests = [
            ("vortex", "Taylor–Green", "Velocity decay", "Space and time"),
            ("channel", "Poiseuille", "Driven channel", "Parabolic profile"),
            ("cavity", "Driven cavity", "Re = 100", "Ghia centreline"),
        ]
        variants = [
            ("refine", "Resolution", "32, 48, 72", "cells per chord"),
            ("step", "Time step", "Baseline, half", "and quarter"),
            ("domain", "Outer box", "Double the", "far-field offset"),
            ("penalty", "Brinkman", "Halve damping", "time scale"),
            ("wake", "Wake history", "Extend to eight", "chord transits"),
        ]
        for i, (name, *_) in enumerate(tests):
            x = 340 + i * 220
            edge(name, "foil", f"M{x} 165V184H560V199", "M560 201l-6 -10h12Z")
        for i, (name, *_) in enumerate(variants):
            x = 120 + i * 220
            edge("foil", name, f"M560 303V318H{x}V330", f"M{x} 333l-6 -10h12Z")
        for i, (name, *labels) in enumerate(tests):
            node(name, 245 + i * 220, 63, labels, BLUE)
        node("foil", 465, 201, ("Foil baseline", "12°  /  Re = 1,000", "One chord transit"), GOLD)
        for i, (name, *labels) in enumerate(variants):
            node(name, 25 + i * 220, 333, labels)
        return "\n".join(parts + ["</svg>"]) + "\n"
    if key == "restart":
        ids = ["donor", "copy", "advance", "measure", "stop"]
    x0 = 25
    cy = 171 if validation else 114
    for i, (a, b) in enumerate(zip(ids, ids[1:])):
        x = x0 + i * 220 + 190
        edge(a, b, f"M{x} {cy}h26", f"M{x + 29} {cy}l-10 -6v12Z")
    if validation:
        edge("gate", "score", "M875 171H890V114H901", "M904 114l-10 -6v12Z")
        edge("gate", "reject", "M875 171H890V232H901", "M904 232l-10 -6v12Z", GOLD)
        rows = [
            ("Match tests", "Ladson angles", "Re = 6 million"),
            ("Build C-grid", "Check geometry", "Set wall model"),
            ("Run SST", "Steady SIMPLE", "Integrate loads"),
            ("Settled?", "Force ranges", "Initial residuals"),
        ]
        node("score", 905, 63, ("Yes  /  score", "Medium mesh", "Compare loads"))
        node("reject", 905, 181, ("No  /  exclude", "18.18° restart", "Diagnostic only"), GOLD)
    else:
        if key == "restart":
            edge("measure", "advance", "M780 165V202H560V173", "M560 166l-6 10h12Z")
            text(25, 208, loop, 16, GREY, "start")
        else:
            edge("update", "predict", "M780 165V218H340V173", "M340 166l-6 10h12Z")
    if not validation and key != "restart":
        text(560, 201, loop, 16, GREY)
    for i, (name, labels) in enumerate(zip(ids, rows, strict=True)):
        node(name, x0 + i * 220, cy - 51, labels, tone if i not in (0, 4) else ICE)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    for key in [*CASES, "validation"]:
        (out / f"{key}.svg").write_text(chart(key), encoding="utf-8")
