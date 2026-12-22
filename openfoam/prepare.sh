#!/bin/bash
# Run from the project root after sourcing OpenFOAM-v2206/etc/bashrc.
set -euo pipefail
[[ ${WM_PROJECT_VERSION:-} == v2206 && -x .venv/bin/python && -d openfoam/case && ! -L runs ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
caseDir=runs/laminar
mkdir -p runs
mkdir "$caseDir"  # never merge into a previous run
sha256sum openfoam/{prepare.sh,mesh.py} openfoam/case/{0,constant,system}/* > "$caseDir/source.sha256"
cp -r openfoam/case/{0,constant,system} "$caseDir/"
.venv/bin/python openfoam/mesh.py > "$caseDir/foil.geo"
(
    cd "$caseDir"
    gmsh -3 -nt 1 -format msh2 foil.geo > log.gmsh 2>&1
    gmshToFoam foil.msh > log.gmshToFoam 2>&1
)
.venv/bin/python - "$caseDir" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1]) / 'constant/polyMesh/boundary'
text = path.read_text()
for name, kind in [('foil', 'wall'), ('frontBack', 'empty')]:
    text, n = re.subn(rf'({name}\s*\{{\s*type\s+)patch;', rf'\g<1>{kind};', text)
    if n != 1:
        raise ValueError(f'unexpected patch definition: {name}')
path.write_text(text)
PY
checkMesh -case "$caseDir" -constant -allGeometry -allTopology > "$caseDir/log.checkMesh" 2>&1
.venv/bin/python -c 'from openfoam.mesh import checked_cells; print(checked_cells(open("runs/laminar/log.checkMesh").read()), "cells; Mesh OK.")'
sha256sum -c --quiet "$caseDir/source.sha256"
shopt -s globstar
for file in "$caseDir"/{0,system}/* "$caseDir"/constant/** "$caseDir"/{source.sha256,foil.geo,foil.msh,log.*}; do
    if [[ -f $file ]]; then sha256sum "$file"; fi
done > "$caseDir/inputs.sha256"
