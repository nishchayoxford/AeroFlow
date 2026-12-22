# Experimental basis · Part B only

We fixed the conditions before generating the first mesh. The primary target is Ladson, NASA TM 4074, Table XI, Re = 6.00 million, Mach 0.15, 120-grit carborundum on **both surfaces at x/c = 0.05**. The public TMR force file separates three grit sizes. The 18 rows in `data/ladson120.csv` come from one zone; the six-million section of the original report confirms the force columns (note the opposite CD/CL column order). Compare at the listed corrected angles, not rounded nominal angles.[7][8]

The TMR treats this regime as essentially incompressible and recommends tripped forces for fully turbulent comparisons. We match Reynolds number using c = U = 1 and kinematic viscosity 1/6,000,000. This is similarity scaling, not the tunnel air speed. Mach effects and tunnel walls are not solved. The SST calculation is turbulent from the nose, not a model of the 5% grit or the short laminar run. We adopt reference freestream turbulence intensity 0.052% and viscosity ratio 0.009 as inlet modelling choices, not measured tunnel conditions.[6][11]

The sharp TMR profile is a rescaling of the finite-edge 0012; its thickness ratio is slightly different. We re-space the lower half of the 225 × 65 TMR C-grid, replace its surface by the corrected sharp formula, mirror, and join the wake. These are AeroFlow grids, not the unmodified TMR grid family.[6][9][14]

Do not score wall pressure against the separate Mach 0.3 free-transition file as if it came from Table XI. Surface pressure, shear and separation are predictions. TMR notes uncertainty near stall and no corresponding measured skin friction. The measured lift fall and drag jump from 17.24° to 18.18° support investigating separation; they do not measure its location.[6][7][10]

Run `python -m engineering.data` for a byte-pinned recheck against both public inputs. It downloads only data. The original report was checked separately. No experimental observations are used in Part A.

## Sources

[6] https://tmbwg.github.io/turbmodels/naca0012_val.html
[7] https://tmbwg.github.io/turbmodels/NACA0012_validation/CLCD_Ladson_expdata.dat
[8] https://ntrs.nasa.gov/citations/19880019495
[9] https://tmbwg.github.io/turbmodels/naca0012_grids.html
[10] https://tmbwg.github.io/turbmodels/NACA0012_validation/CP_Ladson.dat
[11] https://tmbwg.github.io/turbmodels/naca0012_val_sst.html
[14] https://tmbwg.github.io/turbmodels/NACA0012_grids/n0012_225-65.p2dfmt
