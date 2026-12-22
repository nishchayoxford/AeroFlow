![AeroFlow: speed and flux streamlines over the NACA 0012 at 15.27 degrees, computed with OpenFOAM SST](docs/figures/cover.png)

[**Solver workflows**](#solver-workflows) · [**CPU and GPU**](#cpu-and-gpu-performance) · [**Meshes**](#body-fitted-meshes) · [**Wind tunnel**](#wind-tunnel-results) · [**Reproduce**](#reproduce)

# AeroFlow · NACA 0012

AeroFlow follows one airfoil from a finite-volume stencil to a wind-tunnel comparison. The two studies ask different questions:

| Study | What the calculations show |
| :--- | :--- |
| **[A · Solver development](#numerical-solver-development)** · Re = 1,000 | On one Colab host, the Tesla T4 advanced the same equations **2.93× faster** than single-thread C++. Changing the wall treatment had a much larger effect on the loads than changing the hardware. |
| **[B · Engineering assessment](#experimental-validation)** · Re = 6 million | OpenFOAM SST overpredicted drag by **2.68% at 4.11°** and **81.62% at 15.27°**. Converged forces alone would have missed that loss of accuracy. |

[Technical handbook](docs/handbook.md) · [Numerical report](docs/report-a.md) · [Engineering report](docs/report-b.md) · [Colab notebook](notebooks/AeroFlow.ipynb) · [Test runs](https://github.com/nishchayoxford/AeroFlow/actions/workflows/ci.yml)

## Numerical solver development

**Part A · Laminar flow at 12°** | Chord 1 m · Freestream 1 m/s · Kinematic viscosity 0.001 m²/s · Double precision

The foil stays horizontal. The incoming flow supplies the incidence. Watch the shear layers develop above and below the foil, then roll up downstream. The numbers beneath the field are instantaneous lift and drag coefficients from the immersed-body reaction.

![Animated spanwise vorticity and reaction loads during the first eight chord transits of the Python simulation](docs/figures/wake.gif)

*Python simulation, 6,400 steps. Each frame advances 0.1 chord transits. Blue is negative spanwise vorticity and orange is positive, with a fixed scale of ±12 in ω<sub>z</sub>c/U∞. The animation loops back to startup, not to another shedding cycle.* [Frame generator](scripts/wake_movie.py) · [Load history](results/numerics/wake.csv)

### What is being compared?

Python, C++ and CUDA advance the same discrete equations. The independent, body-fitted OpenFOAM run tests the effect of a different numerical method. Only the **separate high-Reynolds-number study** uses experimental data.

![Two evidence paths: the MAC implementations and laminar OpenFOAM comparison above, the SST and experimental force comparison below](docs/architecture.svg)

### Solver workflows

#### 01 · OpenFOAM reference

Gmsh places the wall on the airfoil surface. `pimpleFoam` runs in laminar PISO mode and integrates pressure and viscous traction on that wall. The first comparison is at **one chord transit**, not at an assumed steady state.

![Case 01: generate the prism mesh, predict momentum, correct pressure and flux, and export the one-second state](docs/figures/openfoam.svg)

[Mesh generator](openfoam/mesh.py) · [Case dictionaries](openfoam/case/) · [Run and verification instructions](openfoam/README.md) · [Forces](results/laminar/forces.csv)

#### 02 · Python reference implementation

Pressure lives at cell centres and velocity components live on cell faces. Each Runge–Kutta stage predicts momentum and then solves a pressure equation to remove the predicted divergence. A Brinkman penalty damps fluid motion inside the foil.

![Case 02: build a staggered grid, predict face velocities, solve pressure in a separable basis, project and check conservation](docs/figures/python.svg)

[Momentum fluxes](src/aeroflow/momentum.py) · [Pressure projection](src/aeroflow/projection.py) · [Time integration](src/aeroflow/solver.py) · [Immersed boundary](src/aeroflow/foil.py)

**Two meshes, two definitions of the wall.** The left mesh ends at the solid. The right grid continues through it. Circles and squares mark velocity faces whose control volumes overlap the solid. The lower panels show the same physical area.

![Matched leading-edge views of the 7,284-prism body-fitted grid and the 153 by 92 Cartesian grid, with staggered solid masks](docs/figures/grids.png)

#### 03 · C++17 and OpenMP

The compiled solver reuses scratch arrays, evaluates fluxes face by face and applies the pressure transforms with OpenBLAS. Separate serial and OpenMP builds distinguish compilation gains from parallel scaling.

![Case 03: pass FP64 buffers to C++, apply serial or parallel face updates, solve with BLAS, project, and compare against Python](docs/figures/cpp.svg)

[Python interface](src/aeroflow/native.py) · [Shared point stencil](native/stencil.hpp) · [CPU loop](native/cpu.cpp) · [Parity tests](native/test_native_solver.py)

#### 04 · CUDA and cuBLAS

The initial fields and pressure bases move to the GPU once per advance. The velocity predictor, pressure calculation and correction run on the device. A synchronised event measures the loop; a separate host timer includes setup, transfers and return of the final fields.

![Case 04: upload once, run the two-stage GPU loop with custom kernels and cuBLAS, synchronise and return the fields](docs/figures/cuda.svg)

[CUDA implementation](native/gpu.cu) · [Build settings](CMakeLists.txt) · [Colab notebook](notebooks/AeroFlow.ipynb) · [Returned benchmark](results/numerics/colab.json)

### Verification and sensitivity

The Taylor–Green vortex separates spatial error from time-integration error. Channel flow checks the wall treatment against a parabola. The lid-driven cavity tests recirculation against [Ghia et al.](docs/report-a.md#sources). A [translating vortex](tests/test_flows.py) also tests transport.

![Verification flowchart: vortex, channel and cavity checks before the baseline foil, then grid, step, domain, damping and duration variants](docs/figures/campaign.svg)

![Vortex spatial refinement and temporal refinement approach second-order slopes; foil drag changes under grid refinement](results/numerics/verification.png)

The smooth vortex approaches second order in space and time. That result does not transfer automatically to the immersed wall. **Halving the damping time changed drag by −4.10%**, compared with −1.11% for the finer grid. Halving the timestep left drag unchanged to six decimal places.

At one transit, the baseline maximum absolute divergence was **2.53 × 10⁻¹⁴ s⁻¹** and the net boundary flux magnitude was **2.26 × 10⁻¹⁶ m²/s**. The small continuity error coexists with nonzero slip inside the mask. [Full sensitivity matrix](results/numerics/study.json)

### Where the solvers disagree

![Lift and drag histories for OpenFOAM and MAC between 0.1 and one chord transit, annotated at the common endpoint](docs/figures/startup.png)

The chart starts at 0.1 transits to keep the initial impulse from dominating the scale. At one transit the immersed solver gives **5.05% less lift** and **7.97% more drag** than OpenFOAM. The two methods differ in grid, wall treatment, time integration and force extraction. Neither is experimental truth. [Area-averaged velocity and pressure comparisons](results/numerics/fields.csv)

![Vorticity at eight chord transits, instantaneous lift and drag, and pressure sampled two grid spacings off the foil](results/numerics/wake.png)

*The pressure samples sit two grid spacings above and below the surface. They are not wall measurements. The transient record does not establish a long-time mean.* [Pressure samples](results/numerics/cp.csv) · [Numerical report](docs/report-a.md)

### CPU and GPU performance

**800 steps · 153 × 92 pressure cells · FP64**. Bars show median advance wall time. Dots show individual runs. Compare within each panel: the desktop Ryzen and Colab Xeon are different CPUs and the axes have different scales.

![Five local Ryzen repetitions and three Colab repetitions, including Python, compiled CPU and CUDA timings](results/numerics/performance.png)

| Same-host comparison | Baseline | Faster run | Ratio of medians |
| :--- | ---: | ---: | ---: |
| Ryzen 9 · Python → four-thread C++ | 1.304 s | 0.568 s | **2.30×** |
| Colab · one-thread C++ → Tesla T4 | 2.626 s | 0.896 s | **2.93×** |

The largest reported CUDA difference from Python across the velocity and pressure arrays was **2.84 × 10⁻¹⁴**. The local four-thread CPU also finished sooner than the remote T4 in absolute time. The same-host acceleration ratio is specific to this workload.

![Nsight Systems kernel-time breakdown, dominated by the four dense pressure transforms per stage](docs/figures/kernels.png)

**Where to optimise next:** dense pressure transforms consumed 93.44% of summed GPU kernel time. Nsight Systems recorded no host–device copies between the first and last kernels. This trace covers a separate **80-step, 117 × 76 parity test**. Its percentages are not GPU utilisation or a timing breakdown of the 800-step benchmark.

[CPU samples](results/numerics/cpu.json) · [Colab samples](results/numerics/colab.json) · [Profiler counters](results/numerics/profile.json) · [Timing audit](scripts/performance.py) · [Report A](docs/report-a.md)

---

## Experimental validation

**Part B · NACA 0012 at Re = 6 million** | OpenFOAM k–ω SST · Ladson 120-grit series · Mach 0.15 experiment

The design question is whether the calculated forces are reliable enough to screen operating points. [NASA TM 4074, Table XI](https://ntrs.nasa.gov/citations/19880019495) reports forces with trips at 5% chord on both surfaces. The incompressible simulation matches Reynolds number and measured incidence. Fully turbulent SST approximates the tripped boundary layer; it does not model the grit or transition itself.

![Experimental workflow: match tunnel conditions, check the C-grid, run SIMPLE, accept settled medium-grid points or exclude and inspect the unsteady case](docs/figures/validation.svg)

[Measurement provenance](docs/experiment.md) · [18 experimental rows](data/ladson120.csv) · [Campaign definition](cases/engineering.toml) · [Case automation](engineering/series.py)

### Body-fitted meshes

The C-grid follows the airfoil surface and joins across the wake. The gold boxes locate the two details. The overview shows every second wall-parallel line and every third radial line; the close-ups show every line, at equal x and y scales.

![Medium SST C-grid around NACA 0012, with every mesh line visible in leading-edge and trailing-edge close-ups](docs/figures/cgrid.png)

![Outer boundary conditions, near-foil refinement and wall-normal spacing on the medium grid at 4.11 degrees](results/engineering/mesh.png)

**The outer boundary mattered more than the final refinement.** At 4.11°, increasing the cell count from 46,500 to 98,250 changed drag by −0.28%. Extending the upstream boundary from roughly 20 to 57 chords changed it by −3.82%. The wall-function grids have similar first-layer heights, so this is not a wall-resolution convergence test.

[Grid construction](engineering/mesh.py) · [OpenFOAM mesh writer](engineering/poly.py) · [Grid and domain results](docs/report-b.md#grid-and-far-field-checks-at-411)

### Wind-tunnel results

![Measured force polar and accepted SST predictions for lift, drag, lift-to-drag ratio and signed drag error](results/engineering/performance.png)

*Blue circles are measurements. Open squares are settled medium-grid solutions. The drag axis is logarithmic; one drag count is 0.0001 in C<sub>D</sub>.*

| Incidence | Lift · tunnel / SST | Drag · tunnel / SST | Drag error |
| ---: | ---: | ---: | ---: |
| 0.01° | −0.0122 / 0.0011 | 0.00804 / 0.00798 | −0.80% |
| 4.11° | 0.4397 / 0.4437 | 0.00879 / 0.00903 | +2.68% |
| 10.10° | 1.0775 / 1.0592 | 0.01175 / 0.01532 | +30.42% |
| 15.27° | 1.5280 / 1.4308 | 0.01790 / 0.03251 | +81.62% |
| 18.18° | 1.1886 / excluded | 0.25194 / excluded | Unsettled |

At 4.11°, lift is 0.91% high. At 10.10°, lift still looks close, but the predicted lift-to-drag ratio is **69.1 versus 91.7 measured**. A design decision based on lift alone would miss this efficiency penalty. [Full-precision comparison](results/engineering/validation.csv)

### What changes near the trailing edge?

![OpenFOAM speed with streamlines reconstructed from face fluxes, pressure coefficient and spanwise vorticity at 15.27 degrees](results/engineering/fields.png)

*The cover uses this same 15.27° speed field and flux streamlines. The calibrated panels above use fixed limits to expose near-wake structure; local extrema can exceed the colour scales.*

![Surface pressure coefficient, wall-function y plus and signed wall shear at 4.11 and 15.27 degrees, with a magnified trailing edge](results/engineering/surface.png)

At 15.27°, the computed upper-surface wall shear changes sign near **x/c = 0.917**. This flags local flow reversal in the model. It is neither a measured separation point nor proof of the cause of the drag error. [4.11° wall data](results/engineering/wall-4.11.csv) · [15.27° wall data](results/engineering/wall-15.27.csv)

### Why 18.18° is excluded

The final 100 SIMPLE iterations did not meet the force-settling criterion. A new transient case started from the saved fields to check the unsteady workflow without overwriting the steady run.

![Restart flowchart: copy the unsettled SIMPLE fields to a separate PIMPLE case, advance 800 steps and monitor loads](docs/figures/restart.svg)

![Unsettled SIMPLE iterations compared with the separate physical-time restart at 18.18 degrees](results/engineering/stall.png)

SIMPLE iterations are not elapsed time. The restart covers only **0.2 chord transits**, too short to report a representative post-stall mean. [Restart history](results/engineering/restart.csv) · [Acceptance rules](docs/report-b.md#accuracy-against-wind-tunnel-forces)

> **Engineering recommendation:** use these results for preliminary screening near the tested low-angle condition. Before setting a drag budget or stall margin, test a wider domain, improve near-wall resolution and collect longer unsteady records. [Read Report B](docs/report-b.md)

---

## Reproduce

Use Linux, Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Run these commands from the repository root. The local CPU and OpenFOAM workflows were exercised with Python 3.12, G++ 13, OpenBLAS, Gmsh 4.12.1 and OpenCFD v2206. The two remote measurements are included as [benchmark JSON](results/numerics/colab.json) and [sanitised profiler counters](results/numerics/profile.json). No GPU is required to inspect them.

### 1 · Python and recorded evidence

```bash
git clone https://github.com/nishchayoxford/AeroFlow.git
cd AeroFlow
uv sync --extra dev --frozen
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m engineering.data   # downloads two checksum-pinned public inputs
python -m pytest -q tests
python -m scripts.performance runs/timing-figure
python -m aeroflow.study runs/example --matrix
python -m aeroflow.figures runs/example runs/example-figures
```

### 2 · Compiled CPU and optional GPU

Install CMake ≥ 3.20, a C++17 compiler, OpenMP and OpenBLAS development headers. Run the verification flows before interpreting the foil benchmark.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
cmake -S . -B build-serial -DCMAKE_BUILD_TYPE=Release -DAERO_OPENMP=OFF
cmake --build build-serial --parallel 2
AEROFLOW_LIB=build-serial/libaero.so python -m pytest -q native/test_native_solver.py
OMP_NUM_THREADS=4 python -m pytest -q native/test_native_solver.py
python -m aeroflow.benchmark runs/local.json --repeat 5
```

For Colab, create a source-only archive with `python scripts/colab.py runs/AeroFlow-source.zip`. Open the [notebook](notebooks/AeroFlow.ipynb) on a GPU runtime and supply that archive when prompted. This transfers source to Google; use only files you are authorised to share. Keep raw Nsight files private. See [Report A](docs/report-a.md#5-where-the-gpu-spent-time) for interpretation.

### 3 · OpenFOAM

Source OpenCFD v2206 in Bash first, then activate the project environment. The engineering campaign creates new directories and takes considerably longer than the tests.

```bash
python -m pytest -q engineering/test_native.py engineering/test_restart.py
python -m engineering.series runs/campaign runs/campaign-figures --run
```

For a new laminar run use a **separate clean working copy** without existing `results/laminar` or native output. Follow [the reference instructions](openfoam/README.md), generate the Python matrix above in that copy, then run `python -m scripts.compare runs/example/base runs/fields.csv`. The reference exporter intentionally refuses to replace different evidence. Existing figures and summaries can be inspected without rerunning either campaign.

### 4 · Regenerate the README visuals

The diagrams and timing panels require only the checked-in data. The movie runs the Python solver and checks its sampled history against the archived CSV before saving the frames.

```bash
python -m scripts.flowcharts runs/art
python -m scripts.gallery runs/art --compact
python -m scripts.wake_movie runs/art/wake.gif
```

After generating both OpenFOAM studies and the Python matrix in the same working copy, run `python -m scripts.gallery runs/art --base runs/example/base --sst runs/campaign/sst15` for the cover and detailed mesh views. The underlying diagram source is [editable](scripts/flowcharts.py). The [gallery test](tests/test_gallery.py) checks that every figure is embedded here.

[Tests](tests/) · [CPU regression workflow](.github/workflows/ci.yml) · [Development log, AI assistance and attribution](docs/development.md) · [Back to top](#aeroflow--naca-0012)

No open-source licence has been selected.
