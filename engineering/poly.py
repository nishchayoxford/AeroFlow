"""Serialize one extruded hexahedral layer, joining matching wake vertices."""

import numpy as np

SPAN = 0.1


def foam(path, body, kind="dictionary"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"FoamFile\n{{ version 2.0; format ascii; class {kind}; object {path.name}; }}\n"
        + body
        + "\n"
    )


def write_mesh(path, a, w, velocity):
    m, n = np.subtract(a.shape[:2], 1)
    points = np.arange((m + 1) * (n + 1)).reshape(m + 1, n + 1)
    points[0, -w - 1 :] = points[0, w::-1]
    keep, idx = np.unique(points.ravel(), return_inverse=True)
    coords = a.reshape(-1, 2)[keep]
    ids = idx.reshape(points.shape)
    N = len(keep)
    interior = []
    patches = {"foil": [], "inlet": [], "outlet": [], "emptySides": []}
    for j in range(m):
        for i in range(n):
            owner = int(j * n + i)
            b, c = ids[j, i : i + 2]
            f, d = ids[j + 1, i : i + 2]
            patches["emptySides"].extend(
                [(owner, (b, f, d, c)), (owner, (b + N, c + N, d + N, f + N))]
            )
            for lo, hi, other in (
                (b, c, owner - n if j else None),
                (c, d, owner + 1 if i < n - 1 else None),
                (d, f, owner + n if j < m - 1 else None),
                (f, b, owner - 1 if i else None),
            ):
                face = (lo, hi, hi + N, lo + N)
                if other is None and j == 0 and lo == b and hi == c:
                    if w <= i < n - w:
                        patches["foil"].append((owner, face))
                        continue
                    other = n - 1 - i
                if other is not None:
                    if owner < other:
                        interior.append((owner, other, face))
                else:
                    dx, dy = coords[hi] - coords[lo]
                    side = "inlet" if dy * velocity[0] - dx * velocity[1] < 0 else "outlet"
                    patches[side].append((owner, face))
    interior.sort()
    owners = [k[0] for k in interior]
    faces = [k[2] for k in interior]
    bounds = []
    for name, items in patches.items():
        kind = {"foil": "wall", "emptySides": "empty"}.get(name, "patch")
        bounds.append(f"{name} {{ type {kind}; nFaces {len(items)}; startFace {len(faces)}; }}")
        owners.extend(i[0] for i in items)
        faces.extend(i[1] for i in items)

    def dump(name, kind, lines):
        foam(path / name, str(len(lines)) + "\n(\n" + "\n".join(lines) + "\n)", kind)

    dump(
        "points", "vectorField", [f"({x:.17g} {y:.17g} {z})" for z in (0, SPAN) for x, y in coords]
    )
    dump("faces", "faceList", ["4(%d %d %d %d)" % face for face in faces])
    dump("owner", "labelList", list(map(str, owners)))
    dump("neighbour", "labelList", [str(k[1]) for k in interior])
    dump("boundary", "polyBoundaryMesh", bounds)
