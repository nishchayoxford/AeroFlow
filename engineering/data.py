"""Reproducible, byte-pinned public TMR inputs. No upload is required."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

BASE = "https://tmbwg.github.io/turbmodels/"
ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "forces": (
        "NACA0012_validation/CLCD_Ladson_expdata.dat",
        "78cd2f6aa4968e80f44cbf6c96f699bd9c6e45681d958ec528a10cf72ed23357",
    ),
    "grid": (
        "NACA0012_grids/n0012_225-65.p2dfmt",
        "66817d6bbc9353cb0ca9867f958da1bcce6485f7d68ec7038362a341bdb0fa8c",
    ),
}


def fetch(key):
    url, digest = SOURCES[key]
    file = ROOT / "runs" / "inputs" / Path(url).name
    if file.is_file():
        data = file.read_bytes()
    else:
        with urlopen(BASE + url, timeout=45) as src:
            data = src.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"check TMR source: {key}")
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.exists():
        file.write_bytes(data)
    return data.decode("ascii")


def experiments():
    return np.loadtxt(ROOT / "data/ladson120.csv", delimiter=",", skiprows=1)


if __name__ == "__main__":
    zone = fetch("forces").split('zone, t="120 grit"')[1].split("zone,")[0]
    np.testing.assert_array_equal(experiments(), np.loadtxt(zone.splitlines()))
    fetch("grid")
    print("Verified 18 rows of NASA TM 4074, Table XI (Re=6 million), and TMR mesh input.")
