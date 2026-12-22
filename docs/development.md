# Development log and evidence scope

The order below records implementation decisions, not a reconstructed Git history. The public tree contains source, reports and compact results. Raw cases, traces and machine-local files are excluded.

| Stage | Decision and evidence |
|---|---|
| 1. Verification | Built the MAC pressure operator and flux tests first; separated exact spatial decay from discrete temporal decay. Added channel, cavity and translated-vortex checks. |
| 2. Independent references | Kept a fitted laminar OpenFOAM run separate from the penalty solver. Selected the tripped Ladson series before setting high-Re inputs. Adopted the sharp TMR section consistently. |
| 3. Engineering case | Rejected the first stretched mesh after native geometric checks found poor determinants and aspect ratios. Redistributed lines and subdivided exterior layers instead of relaxing acceptance. Retained the wall-function limitation. |
| 4. Native implementations | Compared the C++ face loop against Python before foil timing. Shared point functions between C++ and CUDA. Used CBLAS and cuBLAS for the same pressure transforms. |
| 5. Sensitivity | Varied grid, step, domain and penalty time separately. Rejected 18.18° as a steady validation point. Used a separate physical-time restart rather than treating iteration number as time. |
| 6. GPU evidence | The operator supplied Colab benchmark JSON and a separate Nsight Systems capture. Audited all reported repeats. Exported privately with Nsight Systems 2025.6.1 and checked kernel order, stream, mesh dimensions and transfer timing. Only a numerical summary of the trace belongs in the project. |
| 7. Review | Added common-area comparison, separate reports, timing audits and tests. Formatted Python imports and source after the measurements; the native solver and foil parameters match the locally prepared Colab bundle. The returned JSON has no source revision identifier, so remote bit-for-bit provenance is not claimed. |

## AI-assisted contributions and responsibility

An AI coding assistant drafted and edited the Python, C++, CUDA, OpenFOAM automation, tests, analysis and documentation, and ran local tools. The project owner provided the brief, selected the scope and returned real Colab artifacts. This is not a claim of unaided authorship. The [technical handbook](handbook.md) links the pressure operator, momentum stencil and force integration to the source so readers can review and reproduce each calculation. Third-party libraries, OpenFOAM, published data and the TMR mesh scaffold remain distinct from project code.

## Evidence boundaries

- GPU and CPU results use separate host records. The downloaded benchmark contains aggregate errors and timings, not raw GPU fields or full test logs. The profiler records a smaller parity test, not the benchmark. No T4 rerun is implied by local tests.
- The Colab benchmark SHA-256 is `68c44db5c33d7714824b80455a67ea9591c6bc9723f4096cc0b0eea3b055380f`. The private trace SHA-256 is `b1349961989619f1b468e83fa185b74f6b3db18597a7d7595c4bb1183b4fc49c`. Do not distribute the raw capture: it stores process environment data.
- CI configuration is provided. Local checks are not evidence of a hosted CI run. Revalidate a clean checkout before release. Preserve raw measurements; use new output paths for later measurements.
- Next development priorities: tag new benchmarks with the source digest, preserve machine-readable test receipts, profile the 800-step workload, run a fixed-physics grid-size sweep, and check the near-wall and domain assumptions in Report B.

## Licence and attribution

No open-source licence has been selected for the original code. Third-party materials retain their respective terms. The [Ghia centreline data](report-a.md#sources) and [Ladson force data](experiment.md) are attributed to their original sources. The engineering scripts fetch the TMR mesh scaffold rather than redistributing the source grid. OpenFOAM, NVIDIA libraries and other dependencies are not bundled.
