"""Reduce the Nsight Systems parity trace to an allowlisted set of counters.

Designed for the single-stream T4 implementation. Fail closed if subsequent
versions change the topology. Never distribute the raw report or SQLite export:
both may contain environment variables and machine identifiers.
"""

import argparse
import json
import math
import sqlite3
from collections import Counter
from pathlib import Path


def check(summary):
    kernels = summary["kernels"]
    stages = 2 * summary["steps"]
    total = sum(x["duration_ns"] for x in kernels.values())
    gemm = sum(x["duration_ns"] for name, x in kernels.items() if "dgemm" in name)
    if not (
        stages > 0
        and summary["kernel_count"] == 8 * stages == sum(x["calls"] for x in kernels.values())
        and all(kernels[k]["calls"] == stages for k in ("predict", "rhs", "diagonal", "project"))
        and 0 < gemm < total == summary["kernel_ns"] <= summary["kernel_span_ns"]
        and math.isclose(100 * gemm / total, summary["gemm_pct"])
        and summary["copies_during_march"] == 0
        and summary["h2d"]["calls"] == 11
        and summary["d2h"]["calls"] == 5
    ):
        raise ValueError("Unexpected timeline for the foil parity test")


def reduce_trace(db):
    db.execute("PRAGMA trusted_schema=OFF")
    args = [
        r[0]
        for r in db.execute(
            "SELECT value FROM META_DATA_CAPTURE WHERE name GLOB 'PROCESS_0:ARGUMENT_*' ORDER BY name"
        )
    ]
    if args != ["-m", "pytest", "-q", "native/test_native_solver.py", "-k", "test_foil_parity"]:
        raise ValueError("Expected the notebook parity test, not the timed study")
    [(gpu,)] = db.execute("SELECT name FROM TARGET_INFO_GPU")
    rows = list(
        db.execute("""SELECT k.start,k.end,k.streamId,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                      JOIN StringIds s ON k.shortName=s.id ORDER BY k.start""")
    )
    if (
        not rows
        or len({r[2] for r in rows}) != 1
        or any(u[1] > v[0] for u, v in zip(rows, rows[1:]))
    ):
        raise ValueError("Expected one ordered, non-overlapping stream")
    kinds = []
    totals = Counter()
    for start, end, _, name in rows:
        if end <= start:
            raise ValueError("Invalid kernel time")
        totals[name] += end - start
        kinds.append("dgemm" if "dgemm" in name else name)
    stages = kinds.count("predict")
    if (
        stages % 2
        or kinds
        != ["predict", "rhs", "dgemm", "dgemm", "diagonal", "dgemm", "dgemm", "project"] * stages
    ):
        raise ValueError("RK stage order changed")
    first, last = rows[0][0], rows[-1][1]
    counts = Counter(r[3] for r in rows)
    total = sum(totals.values())
    out = {
        "device": gpu,
        "workload": "test_foil_parity",
        "steps": stages // 2,
        "kernel_span_ns": last - first,
        "kernel_count": len(rows),
        "kernel_ns": total,
        "gemm_pct": 100 * sum(v for k, v in totals.items() if "dgemm" in k) / total,
        "kernels": {k: {"calls": counts[k], "duration_ns": v} for k, v in totals.most_common()},
    }
    copies = list(
        db.execute("SELECT start,end,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start")
    )
    out["copies_during_march"] = sum(start < last and end > first for start, end, _, _ in copies)
    if any(
        not ((k == 1 and end <= first) or (k == 2 and start >= last)) for start, end, k, _ in copies
    ):
        raise ValueError("Unexpected transfer direction or time")
    for direction, k in [("h2d", 1), ("d2h", 2)]:
        events = [r for r in copies if r[2] == k]
        out[direction] = {
            "calls": len(events),
            "bytes": sum(r[3] for r in events),
            "duration_ns": sum(r[1] - r[0] for r in events),
        }
    nx, ny = copies[0][3] // 8, copies[1][3] // 8
    u = (nx + 1) * ny
    v = nx * (ny + 1)
    shapes = [nx, ny, u, v, nx**2, ny**2, nx**2, ny**2, nx * ny, u, v, u, v, nx * ny, u, v]
    if [r[3] for r in copies] != [8 * s for s in shapes]:
        raise ValueError("Transfer sizes do not match the native FP64 state layout")
    out.update(nx=nx, ny=ny)
    check(out)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sqlite", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    with sqlite3.connect(options.sqlite.resolve().as_uri() + "?mode=ro", uri=True) as db:
        summary = reduce_trace(db)
    with options.output.open("x") as f:
        f.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
