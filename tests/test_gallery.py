"""Visual publication contract: every panel is discoverable on the landing page."""

import re
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from PIL import Image

ART = Path("docs/figures")


def test_inline_figures():
    md = Path("README.md").read_text()
    inline = set(re.findall(r"!\[[^\]]+\]\(([^)]+)\)", md))
    images = {
        str(p)
        for root in ("docs", "results")
        for p in Path(root).rglob("*")
        if p.suffix in {".png", ".gif", ".svg"}
    }
    assert images <= inline
    assert all(Path(name).exists() for name in inline if not name.startswith("https:"))
    for name in ("cover.png", "grids.png", "kernels.png", "wake.gif"):
        with Image.open(ART / name) as image:
            assert image.width >= 900
            if name.endswith("gif"):
                assert image.n_frames == 80
                for i in (0, 39, 79):
                    image.seek(i)
                    assert image.info["duration"] == 100


@pytest.mark.parametrize("case", ["openfoam", "python", "cpp", "cuda", "validation"])
def test_flow(case):
    root = ET.parse(ART / f"{case}.svg").getroot()
    nodes = {n.attrib["id"] for n in root.iter() if "data-x" in n.attrib}
    edges = [(e.get("data-from"), e.get("data-to")) for e in root.iter() if "data-from" in e.attrib]
    assert len(nodes) >= 5 and all(a in nodes and b in nodes for a, b in edges)
    seen = {"start"}
    for _ in nodes:
        seen.update(b for a, b in edges if a in seen)
    assert seen == nodes
    if case == "validation":
        assert ("gate", "reject") in edges and ("gate", "score") in edges
        assert not any(a == "reject" and b == "score" for a, b in edges)
    else:
        assert ("update", "predict") in edges


def test_mesh_and_case_evidence():
    with Image.open(ART / "cgrid.png") as im:
        assert im.width >= 1800
    root = ET.parse(ART / "campaign.svg").getroot()
    branches = {n.get("id") for n in root.iter() if "data-x" in n.attrib}
    assert {
        "vortex",
        "channel",
        "cavity",
        "foil",
        "refine",
        "penalty",
        "domain",
        "step",
        "wake",
    } <= branches
    root = ET.parse(ART / "restart.svg").getroot()
    assert {"donor", "copy", "advance", "measure", "stop"} <= {n.get("id") for n in root.iter()}


def test_wake_clock_and_colours():
    from scripts.wake_movie import clock, encode

    np.testing.assert_allclose(clock(), np.arange(1, 81) / 10)
    np.testing.assert_array_equal(encode(np.array([-99, -12, 0, 12, 99])), [0, 0, 100, 200, 200])
    with pytest.raises(ValueError):
        encode(np.array([np.nan]))
