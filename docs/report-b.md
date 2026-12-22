# Aerodynamic Performance Assessment and Experimental Validation of a NACA 0012 Airfoil

**Engineering report B · Two-dimensional section · Re = 6 million · tripped wind-tunnel comparison**

[Project](../README.md) · [Measurement provenance](experiment.md) · [Computed data and vector figures](../results/engineering/)

## Decision for design use

**Use the present SST results for preliminary low-incidence screening. Do not use them to size a drag budget at high incidence, select peak efficiency or declare a stall margin.** At 4.11°, the computed lift and drag are 0.91% and 2.68% above the measurements. At 10.10° the predicted lift still looks close, but the model gives a lift-to-drag ratio of 69.1 instead of 91.7. At 15.27° drag is 81.6% high despite a settled numerical solution. A larger far field changes the low-incidence drag by more than the medium-to-fine grid change. The close agreement at one operating point therefore cannot establish a general accuracy allowance.

## What was compared

The [source register](experiment.md) identifies Ladson, NASA TM 4074, Table XI. The selected 18-row force series uses 120-grit trips at 5% chord on both surfaces, Mach 0.15 and Reynolds number 6 million. The comparison uses corrected measured angles, including 0.01° rather than rounding to zero. The tunnel data were not used to tune the turbulence closure.

The simulation uses the scaled, sharp TMR NACA 0012 profile, unit chord and freestream speed, kinematic viscosity $1/6{,}000{,}000$ m²/s and unit density. This is a Reynolds-matched incompressible calculation, not a dimensional reconstruction of the tunnel. We neglect compressibility and tunnel walls. Fully turbulent SST from the nose approximates, but does not explicitly reproduce, the grit and pre-trip laminar region. The inlet intensity 0.052% and eddy-to-molecular viscosity ratio 0.009 follow reference computations, not measured tunnel turbulence. Neither the flow fields nor the separation point are experimentally validated by a force polar. This evidence is independent of the low-Reynolds-number solver in [Report A](report-a.md).

## Mesh and solver controls

![Outer boundaries, local C-grid and near-wall spacing](../results/engineering/mesh.png)

*4.11° medium mesh. The first two views subsample the grid for clarity. The nose view shows every line.* A re-spaced TMR scaffold is mirrored, the wake cut is joined, and the grid is extruded one cell over 0.1 chord with empty sides. The normal direction of the freestream classifies the outer faces as prescribed inflow or zero-pressure outlet with backflow handling. The foil is stationary and no-slip. Force coefficients use the projected area scale $c\times\mathrm{span}$ and axes aligned with the freestream.

OpenCFD v2206 `simpleFoam` uses consistent SIMPLE pressure coupling, bounded linear-upwind momentum convection, upwind transport of k and ω and corrected diffusion. The wall conditions are `nutUSpaldingWallFunction`, `omegaWallFunction` and `kqRWallFunction`. These are **wall-function grids**, not wall-resolved SST. All production meshes passed the full geometry and topology checks. Across the four 4.11° grids the worst reported non-orthogonality is 48.29° and maximum skewness 0.581.

### Grid and far-field checks at 4.11°

| Grid | Cells | CL | CD | Median y⁺ |
|---|---:|---:|---:|---:|
| Coarse | 20,100 | .445654 | .009156 | 45.03 |
| Medium | 46,500 | .443701 | .009025 | 44.87 |
| Fine | 98,250 | .443233 | .009000 | 44.81 |
| Extended | 53,664 | .448684 | .008681 | 44.85 |

Fine relative to medium: −0.11% in lift and −0.28% in drag. Extended relative to medium: +1.12% in lift and −3.82% in drag. The upstream extent changes from approximately 20 to 57 chords, with associated outer-grid redistribution. Both are well short of the [TMR reference](https://tmbwg.github.io/turbmodels/naca0012_val.html) distance of almost 500 chords; no far-field vortex correction is applied. Near-wall spacing remains similar across refinements. These comparisons establish local sensitivity, not asymptotic grid independence or a formal uncertainty interval.

## Accuracy against wind-tunnel forces

![Experimental polar, accepted simulation points and drag error](../results/engineering/performance.png)

*Blue: measured positive-incidence series. Open squares: accepted medium-grid solutions only. Drag errors are in counts, one count = 0.0001 in CD. The drag axis is logarithmic.*

| Incidence | Measured CL | SST CL | ΔCL | Measured CD | SST CD | ΔCD / measured CD |
|---|---:|---:|---:|---:|---:|---:|
| 0.01° | −.0122 | .00108 | +.01328 | .00804 | .007975 | −0.80% |
| 4.11° | .4397 | .44370 | +.00400 | .00879 | .009025 | +2.68% |
| 10.10° | 1.0775 | 1.05916 | −.01834 | .01175 | .015325 | +30.42% |
| 15.27° | 1.5280 | 1.43075 | −.09725 | .01790 | .032510 | +81.62% |
| 18.18° | 1.1886 | rejected | — | .25194 | rejected | — |

The four [scored rows](../results/engineering/validation.csv) have mean absolute errors of 0.03322 in lift and 0.004621 in drag. Relative lift error near zero would be misleading: the solution and experiment have different signs. No simulated curve bridges the missing post-stall point.

The acceptance rule requires at least 200 iterations, peak-to-peak ranges below 0.001 for lift and 0.00005 for drag over the final 100 iterations, and last reported initial residuals below $10^{-4}$ for both velocity components, pressure, k and ω. Independent integration of pressure and viscous wall stresses agrees with the native force coefficients to within $3\times10^{-14}$ across these cases. This checks extraction and normalisation, not model accuracy.

## Why high-incidence predictions need more work

![Speed and flux streamlines, pressure and vorticity](../results/engineering/fields.png)

*15.27°, steady SST. Streamlines come from integrated native face fluxes. Cell-to-vertex averaging is used for display; the force check uses native wall data. Colour limits emphasise near-wake structure and saturate local extrema.*

![Wall pressure, wall resolution and shear reversal](../results/engineering/surface.png)

*The positive tangent points toward the trailing edge on each surface. Negative upper-surface stress indicates local reversal.* At 15.27° linear interpolation between adjacent wall samples places the positive-to-negative crossing near $x/c=0.917$. The fraction of wall faces below y⁺ = 30 increases from 6.56% at 4.11° to 29.38% at 15.27°. Peak y⁺ reaches 180.2. The sign change and pressure recovery suggest trailing-edge separation in the model. They do not establish that the tunnel flow separated there. Transition, wall treatment, domain truncation, turbulence discretisation and three-dimensionality have not been isolated.

![Iteration history versus the physical-time restart at 18.18 degrees](../results/engineering/stall.png)

*18.18°. Left: steady solver iterations, not a time series. Right: physical time since restarting from the unsettled field.* The measured lift falls from 1.6347 at 17.24° to 1.1886 at 18.18°. The 18.18° calculation failed the steady gate: final-window lift and drag ranges were 0.7084 and 0.3404. A separate backward-time `pimpleFoam` restart completed 800 steps at Δt = .00025 with maximum logged Courant number 0.2825. It covers only 0.2 chord transits. It demonstrates a functioning unsteady workflow, **not a representative post-stall mean**.

## Recommended engineering checks

1. Repeat 4.11° and 10.10° with a substantially larger or corrected far field. Compare the change with the allowable drag budget before choosing a production domain.
2. Refine the near-wall mesh toward y⁺ ≈ 1 with compatible wall conditions, then test trip/transition and turbulence convection separately. Compare pressure and friction contributions, not just total drag.
3. At high incidence, refine angle spacing and timestep. Run long enough to discard restart transients and compare independent windows of mean, RMS and wake signals. If a two-dimensional model remains inadequate, evaluate spanwise effects and match additional tunnel measurements.
4. Obtain experimental uncertainties and matched pressure distributions before assigning acceptance margins. Do not substitute the separate free-transition pressure dataset.

**Reproduce:** use the [declared campaign](../cases/engineering.toml), [input verification](../engineering/data.py) and [analysis workflow](../engineering/series.py). Native summaries and rejected cases remain visible in the [study record](../results/engineering/study.json).
