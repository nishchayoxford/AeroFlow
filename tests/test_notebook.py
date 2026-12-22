import ast
from pathlib import Path

import nbformat


def test_notebook():
    book = nbformat.read(Path("notebooks/AeroFlow.ipynb"), as_version=4)
    nbformat.validate(book)
    body = "\n".join(c.source for c in book.cells if c.cell_type == "code")
    ast.parse(body)
    assert "AERO_CUDA=ON" in body and "nvidia-smi" in body
    assert body.index("test_native_flow") < body.index("test_foil_parity")
    assert "files.upload()" in body and "git clone" not in body
