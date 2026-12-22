from pathlib import Path
from xml.etree import ElementTree as ET


def test_flow_map():
    root = ET.parse(Path("docs/architecture.svg"))
    ids = [s.get("id") for s in root.iter() if "id" in s.attrib]
    assert len(ids) == len(set(ids))
    edges = {(s.get("data-from"), s.get("data-to")) for s in root.iter() if "data-from" in s.attrib}
    assert {
        ("mac", "numpy"),
        ("mac", "cpp"),
        ("mac", "cuda"),
        ("sst", "error"),
        ("tunnel", "error"),
    } <= edges
    assert all(x in ids and y in ids for x, y in edges)
    assert {y for x, y in edges if x == "tunnel"} == {"error"}
