# AeroFlow technical handbook

[Overview](../README.md) · [Numerical results](report-a.md) · [Engineering assessment](report-b.md) · [Workflows](../README.md#solver-workflows)

Read the program in the order a parcel of fluid encounters it: mesh, momentum, pressure correction, wall force, then the machine that evaluates those operations. The smallest useful experiment is one pressure projection, not a complete airfoil run.

![Two independent paths through the project](architecture.svg)

## 1. What each solver solves

For constant density write $p=P/\rho$ for kinematic pressure. With velocity $\mathbf u=(u,v)$, viscosity $\nu$, prescribed acceleration $\mathbf f$ and a stationary solid mask $\chi$, the custom equations are

$$
\partial_t\mathbf u + \nabla\cdot(\mathbf u\otimes\mathbf u)
= -\nabla p+\nu\nabla^2\mathbf u+\mathbf f-\chi\mathbf u/\eta,
\qquad \nabla\cdot\mathbf u=0.
$$

The damping term has acceleration units because $\eta$ is a time. It vanishes in pure fluid. In the verification problems the mask is zero, and only Poiseuille flow has imposed acceleration. In the laminar OpenFOAM problem the fluid domain ends at a fitted no-slip surface, with no damping. Part B solves Reynolds-averaged equations instead. A GPU implementation changes the evaluation of the discrete equations, not the governing physics.

Using chord $c$ and speed $U_\infty$ gives time scale $c/U_\infty$ and viscous coefficient $Re^{-1}=\nu/(U_\infty c)$. Consequently one second in the unit-speed, unit-chord custom run is one chord transit. With a horizontal section and positive incident v, unit drag and lift directions are $(\cos\alpha,\sin\alpha)$ and $(-\sin\alpha,\cos\alpha)$. Rotating the airfoil as well would double-count incidence.

## 2. Geometry, grid and storage

[Geometry](../src/aeroflow/geometry.py) · [Mesh and sampling](../src/aeroflow/foil.py) · [Case](../cases/foil.toml)

The TMR polynomial uses $s=1.008930411365$, $z=sx$ and the half-thickness

$$
y_t=\frac{0.6}{s}\left(0.2969\sqrt z-0.126z-0.3516z^2+0.2843z^3-0.1015z^4\right).
$$

Set both endpoints to zero. The extension to a sharp edge and rescaling slightly change the nominal thickness ratio. Both studies use this same definition. The Cartesian core has constant spacing $h=1/n$ on $[-0.25,1.5]\times[-0.25,0.25]$. The outer intervals grow geometrically; a scalar root solve fits the last grid edge to the far boundary. This is tensor-product stretching, not adaptive refinement. The full grid size is not n × n.

```text
                v[j+1,i] ↑
        +-----------●-----------+
        |                       |
 u[j,i] ● →       p[j,i]        ● → u[j,i+1]
        |                       |
        +-----------●-----------+
                  v[j,i] ↑
```

`p` has shape `(ny,nx)`, `u` is `(ny,nx+1)` and `v` is `(ny+1,nx)`. Positive faces point along positive coordinates, not the outward normal of every cell. For instance the left face contributes **minus** u to a cell's net outflow. Arrays are C-contiguous binary64. Duplicate periodic end faces are stored explicitly.

## 3. From fluxes to an acceleration

[Python stencil](../src/aeroflow/momentum.py) · [C++/CUDA stencil](../native/stencil.hpp) · [Independent stencil test](../tests/test_momentum.py)

Integrating continuity over a rectangle cancels its area and gives

$$
(D\mathbf u)_{ji}=\frac{u_{j,i+1}-u_{j,i}}{\Delta x_i}
+\frac{v_{j+1,i}-v_{j,i}}{\Delta y_j}.
$$

Adjacent cells use the same face flux with opposite signs. Multiplying D by each cell area and summing therefore leaves only boundary flux. A small global sum alone can hide large compensating local errors. Check both.

The u control volume straddles two pressure cells of widths L and R. Its width is $w=(L+R)/2$, height H. Let $q$ denote its velocity. The east transported velocity $q_e=(q+q_E)/2$ also advects through that face. Across the north edge, the flux comes from two half faces; its mean advecting speed is $v_n=(L v_{n,L}+R v_{n,R})/(L+R)$. Thus

$$
C_u=\frac{q_e^2-q_w^2}{w}+\frac{v_n(q_N+q)-v_s(q+q_S)}{2H}.
$$

Diffusion uses a difference of gradients. Its x part is $[(q_E-q)/R-(q-q_W)/L]/w$; in y use the distances between adjacent row centres. `component` receives transposed v and u for the y equation. Native code changes strides at compile time instead of copying a transpose. The centred formula has second-order support in the uniform smooth interior. Ghost faces, stretching interfaces and the immersed mask need separate evidence.

| Case | Normal velocity and ghost rules | Pressure |
|---|---|---|
| Taylor–Green | Periodic x and y | Periodic, remove constant mode |
| Plane channel | Periodic x, stationary walls in y | Periodic x, homogeneous Neumann on walls; force supplies the gradient |
| Lid cavity | No penetration, top tangential speed 1, other walls stationary | Homogeneous Neumann, remove constant mode |
| Foil | West/north/south prescribed; east half-volume, zero exterior gradient for prediction | Zero east face pressure, homogeneous Neumann elsewhere |

At a prescribed tangential wall velocity $q_b$, use $q_g=2q_b-q$ so the face average is $q_b$. Corner singularities in the lid problem make local pointwise accuracy different from smooth vortex convergence.

## 4. The projection and its sign

[Projection](../src/aeroflow/projection.py) · [Projection tests](../tests/test_projection.py)

Write the correction as $\mathbf u^+=\mathbf u^*-\Delta t Gp$. Apply D and require zero corrected divergence. With $A=-DG$ this gives

$$
Ap=-D\mathbf u^*/\Delta t=b, \qquad D\mathbf u^+=\Delta t(Ap-b).
$$

The second identity is a useful debugging tool for a **single stage**. The final stored velocity is an RK combination, whereas the reported pressure defect belongs to the second stage. Do not compare these diagnostics as if they necessarily obey that identity after averaging.

At an interior face use adjacent pressure differences divided by centre distance. At the east outlet, pressure falls from the last centre to zero over a half cell, so the corrected u receives $+2\Delta t\,p_{last}/\Delta x_{last}$. A full-cell distance here destroys compatibility with the assembled matrix. A periodic or closed domain needs a compatible RHS and a gauge: a constant pressure produces no velocity change. Zeroing the null mode does not repair physically inconsistent net flux.

### Why the pressure solve can use matrix multiplication

In one direction form incidence matrix B, diagonal centre distances d and mass matrix $M=\mathrm{diag}(\Delta x)$. Integrated diffusion gives $K=B^T\mathrm{diag}(1/d)B$. The normalised operator $M^{-1}K$ is not generally symmetric in ordinary Euclidean coordinates. Solve $KQ=MQ\Lambda$ with $Q^TMQ=I$. The forward transform is $F=Q^TM$, not simply $Q^T$.

In two dimensions each mode has eigenvalue $\lambda_{y,j}+\lambda_{x,i}$. With $\odot$ denoting componentwise multiplication:

$$
p=Q_y[(F_y b F_x^T)\odot H]Q_x^T,\qquad
H_{ji}=1/(\lambda_{y,j}+\lambda_{x,i})
$$

for positive sums, and zero for the null mode. The tensor basis is reusable because the body enters the momentum RHS, not the Poisson matrix. The sparse Kronecker sum checks the result without reusing the transform. Dense basis setup costs $O(n_x^3+n_y^3)$; application costs $O(n_x n_y(n_x+n_y))$ per stage. This is a deliberate small-grid trade-off. General fitted grids or variable-density coefficients would require a different treatment.

## 5. Time integration and stability

[Time loop](../src/aeroflow/solver.py) · [Verification](../src/aeroflow/verify.py) · [Sensitivity matrix](../src/aeroflow/study.py)

```text
R(q) = viscosity − conservative convection + forcing − damping
stage(q):
    provisional = q + dt R(q)
    pressure = solve(-div(provisional)/dt)
    return provisional - dt grad(pressure)
for each step:
    a = stage(q)
    b = stage(a)
    q = (q + b)/2
```

This is projected SSP RK2. Both endpoints in the final convex combination are divergence-free to solver precision. The last projection pressure is available for diagnostics; the velocity order test does not guarantee a second-order wall-pressure history.

The pre-run screens are $\Delta t(1/\eta+8\nu n^2)\le1.5$ and $3n\Delta t\le0.55$. The first bounds a uniform-grid diffusive plus damping rate; the second anticipates convection. Sampling additionally enforces $\Delta t(\max|u|+\max|v|)/h_{min}\le0.55$. These are empirical safety screens, not a proof: explicit RK2 with purely imaginary centred-advection eigenvalues is not neutrally stable. Check refinement, finite values, residual and energy behaviour. The benchmark disables intermediate output and checks endpoints; the Python study also checks sampled histories.

For the vortex, $u=\sin x\cos y\exp(-2\nu t)$ and $v=-\cos x\sin y\exp(-2\nu t)$. The discrete mode instead decays as $\exp[-8\nu t\sin^2(h/2)/h^2]$. Using the discrete solution at fixed grid isolates temporal error. The translating test adds a uniform velocity to force actual transport. In the channel $\nu u''+8\nu=0$ with zero wall values gives $u=4y(1-y)$. The cavity compares interpolated centreline u against published numerical samples, not an analytic function.

## 6. Force and pressure interpretation

Each velocity dual volume uses a 6 × 6 midpoint estimate of the fraction in the body. The stationary penalty removes fluid momentum. The reported reaction per span is its opposite, $\rho h^2\sum \chi q/\eta$ per component, using the uniform core containing the mask. Resolve the vector onto drag and lift axes and divide by $\rho U_\infty^2 c/2$. A smaller η reduces slip but increases stiffness. The damping layer is not guaranteed to be spatially resolved; do not equate this instantaneous volume reaction with an exact surface stress integral.

The plotted $C_p=2(p-p_\infty)/U_\infty^2$ uses kinematic pressure. The custom sample lies two cell widths vertically outside the foil. The OpenFOAM SST wall pressure uses owner values under a checked zero-gradient condition. Vorticity is $\partial_x v-\partial_y u$; the wake plot masks the interior. [Area comparison](../scripts/compare.py) clips native cells to common off-body rectangles instead of pairing unrelated nearest neighbours.

## 7. C++ and GPU implementation

[FFI contract](../src/aeroflow/native.py) · [CPU](../native/cpu.cpp) · [GPU](../native/gpu.cu) · [Shared point operations](../native/stencil.hpp)

1. Python creates masks and bases once. `ctypes` passes shape-checked, aligned FP64 buffers in the order defined by `Slot`. Field copies protect the initial state. The C ABI returns an integer status rather than letting a C++ exception cross into Python.
2. C++ allocates stage and transform scratch arrays before timing, not inside the timestep loop. Static OpenMP loops write distinct faces or cells; implicit barriers separate stages. CBLAS performs four dense products per projection. More threads are not free: coordination and the serial BLAS fraction eventually limit scaling.
3. CUDA allocates state, basis and work arrays once per advance. The host enqueues the stages; field data stay resident. Consecutive threads access consecutive x indices. One predictor launch covers both momentum components and combines advection, diffusion, forcing and damping. It must complete before divergence reads neighbouring predicted faces.
4. cuBLAS interprets row-major P as column-major $P^T$. To implement $Y P X^T$, first form $P^T Y^T$, then left-multiply by X. A non-square foil grid is a useful guard against swapped leading dimensions. The inverse eigenvalue is applied by a separate point kernel between the forward and backward products.
5. Events bracket the loop on the same stream. Synchronising the stop event measures completed work, not just submission. A host timer surrounds the entire call. The device timeline, CPU API times and end-to-end wall clock overlap; they cannot be added together. Allocation and cleanup are managed by a scoped resource object.

```text
Host initial state ──11 copies──▶ device arrays
                                  ┌─────────────────────────────┐
                                  │ predict → divergence         │
                                  │ 2 GEMMs → scale → 2 GEMMs    │ × 2 stages per step
                                  │ correct → next stage         │
                                  └─────────────────────────────┘
Host checks        ◀──5 copies── final u, v, p, provisional u, v
```

[Timing audit](../scripts/performance.py) and [trace reducer](../scripts/profile_gpu.py) answer different questions. The T4 trace shows dense products dominate one small parity run. A proposed multigrid or structured line-solve alternative must first match divergence and force tolerances and then be timed on the same hardware. For library conventions see [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) and [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html).

## 8. Industrial workflow

[Case](../engineering/case.py) · [Grid](../engineering/mesh.py) · [Wall integration](../engineering/reduce.py) · [Transient restart](../engineering/restart.py)

Reynolds averaging introduces $-\overline{u_i'u_j'}$. In an eddy-viscosity closure this becomes $2\nu_t S_{ij}-(2/3)k\delta_{ij}$ with $S_{ij}=(\partial_j U_i+\partial_i U_j)/2$. SST blends near-wall k–ω behaviour with an outer transformed formulation and limits eddy viscosity. OpenFOAM supplies the turbulence equations; they are not implemented in the custom solver. The inlet choices give $k=1.5(U_\infty I)^2$, $\nu_t=0.009\nu$ and $\omega=k/\nu_t$.

Wall resolution depends on $y^+=u_\tau y/\nu$, where $u_\tau=\sqrt{|\tau_w|/\rho}$. At separation the shear approaches zero, so low y⁺ there alone does not mean adequate wall resolution. The plotted y⁺ is the OpenFOAM wall-function diagnostic. Evaluate the distribution and pressure gradient, not just a mean. Independent force integration uses the outward fluid face vector and the negative of OpenFOAM's wall shear vector for the load on the solid. Reversals use the signed shear along the surface pointing toward the trailing edge.

`simpleFoam` advances nonlinear iterations, not physical time. `pimpleFoam` starts a distinct physical clock from saved velocity, pressure, flux and turbulence fields. Rejected steady iterations and short restarts never enter the accepted experimental polar. [Report B](report-b.md) shows why these distinctions matter.
