# Numerical Development, Verification and GPU Acceleration of an Incompressible Navier–Stokes Solver

**Technical report A · NACA 0012 · Re = 1,000 · 12° · FP64**

[Project](../README.md) · [Derivation and code map](handbook.md) · [Benchmark data](../results/numerics/) · [Independent reference](../openfoam/README.md)

## Finding

On a Colab Xeon/Tesla T4 runtime, advancing the same 800 steps took **0.896 s on the GPU versus 2.626 s in single-thread C++**. The 2.93× ratio includes allocation, transfers and return of the final fields. The largest reported pointwise difference from Python was $2.84\times10^{-14}$. The numerical method matters more to the loads than the computing backend: at one chord transit the immersed calculation gave 5.05% less lift and 7.97% more drag than the fitted OpenFOAM calculation. Neither supplies experimental truth.

## 1. Problem and verification

A stationary, horizontal, sharp TMR section extends from $x=0$ to $1$ m. Uniform initial and incident velocity is $(\cos12^\circ,\sin12^\circ)$ m/s. The kinematic viscosity is 0.001 m²/s, with unit density and no turbulence closure. The baseline domain is $[-4,9]\times[-5,5]$ m. Three boundaries prescribe velocity, while the east boundary fixes zero kinematic pressure. There is no spanwise variation.

Python, C++ and CUDA use the same stretched, staggered MAC grid, conservative face momentum update, Brinkman damping and two projected Runge–Kutta stages. Each pressure solve uses a mass-weighted eigenbasis in each direction. The sparse operator is also assembled separately for the residual check. The [handbook](handbook.md) explains the discretisation and its limitations.

| Check before interpreting the foil | Resolution or step | Error | Interpretation |
|---|---|---|---|
| Decaying Taylor–Green vortex | 16², 32², 64² | 1.482e-3, 3.717e-4, 9.300e-5 | Velocity vector RMS; observed orders 1.996 and 1.999 |
| Discrete vortex decay, 32² | Δt = 0.04, 0.02, 0.01 | 1.733e-6, 4.320e-7, 1.078e-7 | Maximum u error; orders 2.004 and 2.002 |
| Plane Poiseuille flow | 16², 32² | 3.905e-3, 9.762e-4 | Maximum departure from steady profile at t = 12; order 2.000 |
| Driven cavity, Re = 100 | 32² | 2.085e-3 | Max absolute u discrepancy at Ghia centreline samples, t = 16 |

![Two verification trends and the immersed drag response](../results/numerics/verification.png)

*Dashed lines indicate a second-order slope, not fitted data. The right panel is a foil sensitivity test, not a claim of second-order wall accuracy.* The translating-vortex regression also exercises advection. The cavity is a published **numerical** reference, not an experiment. These errors are from the [Python matrix](../results/numerics/study.json); native tests apply the same oracles and compare arrays. The supplied Colab JSON documents the foil run, not a standalone transcript of every notebook assertion.

## 2. Which choices change the predicted forces?

Each row changes one input relative to the baseline; the endpoint is 1 s. Lift and drag are instantaneous penalty reactions normalised by dynamic pressure and chord per unit span. Slip is mask-weighted RMS speed in the immersed region, divided by freestream speed.

| Change | Grid | Δt (s) | CL | CD | Slip |
|---|---:|---:|---:|---:|---:|
| 32 core cells/chord | 117 × 76 | .00125 | .810798 | .252809 | .02257 |
| **48 core cells/chord** | **153 × 92** | **.00125** | **.803294** | **.241860** | **.02156** |
| 72 core cells/chord | 204 × 112 | .00125 | .798993 | .239183 | .02042 |
| Half step | 153 × 92 | .000625 | .803293 | .241860 | .02156 |
| Quarter step | 153 × 92 | .0003125 | .803293 | .241860 | .02156 |
| Double exterior distances | 169 × 106 | .00125 | .793231 | .240523 | .02143 |
| Halve damping time to .00125 s | 153 × 92 | .00125 | .827422 | .231938 | .01210 |

The largest sampled baseline CFL bound was 0.1733. At the endpoint the maximum absolute divergence was 2.53e-14 s⁻¹, the net boundary flux magnitude 2.26e-16 m²/s and the final-stage algebraic pressure defect 1.18e-11 s⁻². These diagnose continuity and linear solution, not no-slip accuracy. Halving the damping time changed lift by +3.00% and drag by −4.10%; refining to 72 cells/chord changed them by −0.54% and −1.11%. A coupled mesh and penalty study is more useful here than another timestep halving. These are sensitivities, not uncertainty bounds.

![Startup, evolving wake, and off-wall pressure](../results/numerics/wake.png)

*The separate extension reaches eight chord transits. The plot omits the earliest force impulse for readability; [sampled reactions](../results/numerics/wake.csv) retain the first scheduled sample. The [pressure curves](../results/numerics/cp.csv) use a two-cell vertical offset, not wall traction.* Kurtuluş investigated unsteady NACA 0012 flow at this Reynolds number. The study motivates a longer wake record; a developed spectrum or mean cannot be compared to a single startup state.

## 3. Independent discretisation

OpenCFD v2206 `pimpleFoam` used an independently generated 7,284-prism body-fitted mesh, a no-slip wall, 1,000 steps of 0.001 s and pressure plus viscous traction. Its maximum logged Courant number was 0.8064. The one-thread process took 8.38 s and peaked at 123,352 KiB including solver I/O. Different grids, pressure algorithms, time integration, output and load definitions preclude a hardware speedup claim.

| t = 1 s | Immersed MAC | Fitted OpenFOAM | MAC relative to fitted |
|---|---:|---:|---:|
| CL | .803294 | .846026 | −5.05% |
| CD | .241860 | .224008 | +7.97% |

An independent [area sampling script](../scripts/compare.py) intersects native triangles and Cartesian cells with the same rectangles, checks full coverage and averages piecewise-constant values. Adjacent MAC faces are averaged to centres. The gauge is unchanged; MAC pressure is from the last stage. [All boxes, components and coordinates](../results/numerics/fields.csv).

| Box | MAC u | Fitted u | MAC v | Fitted v | MAC p/ρ | Fitted p/ρ |
|---|---:|---:|---:|---:|---:|---:|
| Above section | .99459 | 1.06562 | .01640 | .01014 | −.31516 | −.30432 |
| Below section | .99305 | .98909 | .05266 | .04696 | .03868 | .03939 |
| Near wake | .84394 | .84756 | .05899 | .06066 | .01007 | .01192 |

The near-wake mean u differs by only 0.00362 m/s, but the upper box differs by 0.0710 m/s. The lower-minus-upper kinematic pressure contrast is 0.35383 versus 0.34372 m²/s². Agreement in a wake average does not establish local wall accuracy. The independent mesh also needs refinement. Before treating transient penalty reactions as surface loads, close a control-volume momentum balance including the fluid inside the fictitious solid.

## 4. Performance at fixed physical time

![Host-specific wall-time distributions](../results/numerics/performance.png)

*Bars are medians of the advance call; dots are every repeat. Each panel has its own time scale. The slow first Python repeat in Colab was retained.* The harness starts a fresh worker per mode, warms it with five steps, reuses immutable geometry and restarts each repeat from identical initial fields. History sampling is disabled for timing. BLAS uses one thread; OpenMP parallelises point operations only. No reduced precision or different pressure tolerance is used to obtain speedup.

| Host / mode | Loop median (s) | Loop ms/step | Advance median (s) | Batch wall (s) | Peak host KiB |
|---|---:|---:|---:|---:|---:|
| Ryzen / Python | 1.3042 | 1.6302 | 1.3042 | 7.091 | 85,884 |
| Ryzen / C++ serial | 1.0189 | 1.2737 | 1.0192 | 5.430 | 87,280 |
| Ryzen / OpenMP 1 | .9987 | 1.2483 | .9990 | 5.330 | 88,260 |
| Ryzen / OpenMP 4 | .5678 | .7097 | .5682 | 3.186 | 87,564 |
| Colab / Python | 3.8152 | 4.7690 | 3.8153 | 14.359 | 87,920 |
| Colab / OpenMP 1 | 2.6251 | 3.2814 | 2.6258 | 8.490 | 89,872 |
| Colab / T4 | .8937 | 1.1171 | .8957 | 3.919 | 365,264 |

- [Local](../results/numerics/cpu.json): Ryzen 9 8945HS, Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, five repeats. Serial C++ vs Python: 1.28×. Four vs one thread in the same OpenMP build: 1.76×. Combined loop ratio vs Python: 2.30×. The median share spent in the timed projection section rises from 52.6% to 76.9% as other operations accelerate.
- [Colab](../results/numerics/colab.json): Xeon at 2.00 GHz, Tesla T4, driver 580.82.07, Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, three repeats. CUDA event timing gives **2.94× vs OpenMP 1** and **4.27× vs Python**. Advance wall time gives **2.93×** and **4.26×** respectively. The measured local four-thread run finished sooner than the T4 run; these are different machines, not controlled competitors.
- Loop time is a CPU monotonic interval or synchronised CUDA event interval. Advance includes wrapper and per-call costs, excluding case construction and postprocessing. Batch wall includes interpreter startup, warmup, all repeats, validation and I/O. RSS is host memory, not VRAM. The explicitly allocated CUDA arrays occupy 1,758,456 bytes; library and context memory are additional.
- Every Colab CUDA repeat reports CL = .8032937263424509, CD = .24185973486609633, maximum divergence 2.33e-14 and pressure defect 8.75e-12. The largest absolute u, v and pressure differences from Python were 3.11e-15, 1.83e-15 and 2.84e-14 respectively. These are reported maxima, not independently recovered device arrays. Three repeats characterise this workload, not a scaling law.

## 5. Where the GPU spent time

The [Nsight Systems aggregate](../results/numerics/profile.json) is **a separate 117 × 76, 80-step foil parity test**, not the timed 153 × 92 case. The export identifies `test_foil_parity`. Array sizes agree with the inferred mesh. A single stream carried 1,280 kernels in 160 complete RK stages. The following fractions use the sum of device kernel durations, 164.659 ms, not host time or GPU utilisation.

| GPU operation | Calls | Kernel time (ms) | Share |
|---|---:|---:|---:|
| cuBLAS FP64 transforms, both orientations | 640 | 153.852 | 93.44% |
| Fused momentum predictor | 160 | 7.761 | 4.71% |
| Projection correction | 160 | 1.402 | 0.85% |
| Divergence RHS | 160 | 1.276 | 0.77% |
| Modal diagonal scaling | 160 | .368 | 0.22% |

Eleven uploads (671,752 bytes) preceded the first kernel and five downloads (358,768 bytes) followed the last. There were **no recorded copies between the first and last kernels**. The transfer record supports the resident-state design. The next experiment is to profile the timed mesh over several sizes, then compare a different pressure algorithm at fixed residual and load tolerances. That would measure an algorithmic change separately from hardware acceleration.

## Evidence and reproduction

Start at [the run guide](../README.md#reproduce). The [audit](../scripts/performance.py) recalculates medians and checks matched settings, error bounds and memory layout. The [trace reducer](../scripts/profile_gpu.py) rejects mixed workloads or a changed stage sequence. To reproduce with the original private report and a compatible Nsight CLI (export tested with 2025.6.1):

```bash
nsys export --type sqlite -o runs/trace.sqlite /path/to/aeroflow.nsys-rep
python -m scripts.profile_gpu runs/trace.sqlite runs/profile.json
cmp runs/profile.json results/numerics/profile.json
```

Do not publish raw traces or SQLite exports: they contain process metadata. The aggregate is sufficient to inspect the measured counts and durations.

### Sources

- Ghia, Ghia & Shin (1982), [High-Re solutions for incompressible flow](https://doi.org/10.1016/0021-9991(82)90058-4), Table I; [centreline transcription](https://mscm.gitlab.io/computational-fluids/_downloads/f4ec7bf327f4e3826f24ab0044d196ca/plot_u_y_Ghia100.csv).
- Angot, Bruneau & Fabrie (1999), [A penalization method to take into account obstacles in incompressible viscous flows](https://link.springer.com/article/10.1007/s002110050401).
- Kurtuluş (2015), [On the unsteady behavior of the flow around NACA 0012 airfoil with steady external conditions at Re=1000](https://doi.org/10.1260/1756-8293.7.3.301).
