"""Conservative area sampling of the two distinct t=1 airfoil solutions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BOXES = {
    "upper": (0.2, 0.8, 0.10, 0.20),
    "lower": (0.2, 0.8, -0.20, -0.10),
    "wake": (1.1, 1.5, -0.10, 0.20),
    "inflow": (-1.0, -0.5, -0.15, 0.15),
}


def overlap(vertices, box):
    """Sutherland-Hodgman clipping, then the area from oriented edges."""
    poly = list(vertices)
    for axis, bound, sign in [(0, box[0], 1), (0, box[1], -1), (1, box[2], 1), (1, box[3], -1)]:
        if not poly:
            return 0.0
        clipped = []
        for a, b in zip(poly[-1:] + poly[:-1], poly, strict=True):
            keep = sign * (b[axis] - bound) >= 0
            if keep != (sign * (a[axis] - bound) >= 0):
                t = (bound - a[axis]) / (b[axis] - a[axis])
                clipped.append(tuple(a[i] + t * (b[i] - a[i]) for i in (0, 1)))
            if keep:
                clipped.append(b)
        poly = clipped
    return 0.5 * abs(
        sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(poly, poly[1:] + poly[:1], strict=True))
    )


def average(values, weights, area):
    if not np.isclose(weights.sum(), area, rtol=1e-9, atol=1e-12) or not np.isfinite(values).all():
        raise ValueError("Incomplete or invalid sampling box")
    return weights @ values / area


def triangles(path, centres):
    def lines(name):
        return (path / name).read_text().split("\n(\n", 1)[1].split("\n)", 1)[0].splitlines()

    points = np.array([row.strip("()").split() for row in lines("points")], float)
    result = np.full((len(centres), 3, 2), np.nan)
    for owner, face in zip(lines("owner"), lines("faces"), strict=True):
        if face.startswith("3("):
            xyz = points[np.fromstring(face[2:-1], dtype=int, sep=" ")]
            if np.all(xyz[:, 2] == 0):
                result[int(owner)] = xyz[:, :2]
    np.testing.assert_allclose(result.mean(axis=1), centres, atol=1e-10, rtol=1e-10)
    return result


def compare(folder, output):
    ref = json.loads(Path("results/laminar/summary.json").read_text())
    source = Path("runs/laminar-fields.npz")
    if hashlib.sha256(source.read_bytes()).hexdigest() != ref["sha256"][source.name]:
        raise ValueError("Reference hash mismatch")
    row = json.loads((folder / "summary.json").read_text())
    if (
        row["t"] != ref["time"]
        or row["parameters"]["alpha"] != ref["alpha_deg"]
        or ref["re"] != 1000
    ):
        raise ValueError("Different comparison conditions")
    native = np.load(source)
    tri = triangles(
        Path("runs/laminar/constant/polyMesh"), np.column_stack((native["x"], native["y"]))
    )
    fitted = np.column_stack([native[k] for k in ("u", "v", "p")])
    mac = np.load(folder / "flow.npz")
    for key, axis in [("u", 1), ("v", 0)]:
        faces = np.moveaxis(mac[key], axis, 0)
        np.testing.assert_allclose(
            np.moveaxis(0.5 * (faces[1:] + faces[:-1]), 0, axis), mac[key + "c"]
        )
    cart = np.column_stack([mac[k].ravel() for k in ("uc", "vc", "p")])
    with output.open("x") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["box", "x0", "x1", "y0", "y1", "mac_u", "mac_v", "mac_p", "foam_u", "foam_v", "foam_p"]
        )
        for name, box in BOXES.items():
            left, r, b, t = box
            area = (r - left) * (t - b)

            def width(edges, lo, hi):
                return np.maximum(0, np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo))

            weights = np.outer(width(mac["y"], b, t), width(mac["x"], left, r)).ravel()
            first = average(cart, weights, area)
            second = average(fitted, np.array([overlap(poly, box) for poly in tri]), area)
            writer.writerow([name, *box, *first, *second])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.base_folder, args.output)
