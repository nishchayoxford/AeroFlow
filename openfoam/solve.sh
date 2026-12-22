#!/bin/bash
# One fresh, pre-checked case. No restart or overwrite.
set -euo pipefail
set -C
caseDir=runs/laminar
[[ ${WM_PROJECT_VERSION:-} == v2206 && ! -L runs && ! -L $caseDir && -d $caseDir ]]
[[ ! -e $caseDir/log.pimpleFoam && ! -e $caseDir/1 && ! -e $caseDir/postProcessing ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c --quiet "$caseDir/source.sha256"
sha256sum -c --quiet "$caseDir/inputs.sha256"
.venv/bin/python -c 'from openfoam.mesh import checked_cells; print(checked_cells(open("runs/laminar/log.checkMesh").read()), "cells; Mesh OK.")'
sha256sum openfoam/solve.sh "$caseDir/inputs.sha256" > "$caseDir/launch.sha256"
cpu=$(.venv/bin/python -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" timeout -k 5s 680s /usr/bin/time -o "$caseDir/timing.txt" -f '%e %M %x' \
    pimpleFoam -case "$caseDir" > "$caseDir/log.pimpleFoam" 2>&1
postProcess -case "$caseDir" -func writeCellCentres -time 1 > "$caseDir/log.centres" 2>&1
for stage in source inputs launch; do sha256sum -c --quiet "$caseDir/$stage.sha256"; done
shopt -s globstar
for file in "$caseDir"/{launch.sha256,log.pimpleFoam,log.centres,timing.txt} "$caseDir"/{1,postProcessing}/**; do
    if [[ -f $file ]]; then sha256sum "$file"; fi
done > "$caseDir/outputs.sha256"
