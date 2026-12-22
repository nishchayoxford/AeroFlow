"""Pack only the public-facing solver inputs, never a home directory or run logs."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def bundle(out):
    files = [
        Path("CMakeLists.txt"),
        Path("pyproject.toml"),
        Path("cases/foil.toml"),
        Path("cases/smoke.toml"),
        Path("native/test_native_solver.py"),
        Path("src/aeroflow/ghia.csv"),
    ]
    for pattern in ["native/*.cu", "native/*.hpp", "native/*.cpp", "src/aeroflow/*.py"]:
        files += sorted(Path(".").glob(pattern))
    out.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(out, "x") as z:
        for f in files:
            z.writestr(ZipInfo(f.as_posix()), f.read_bytes(), compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    bundle(p.parse_args().path)
