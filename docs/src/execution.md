# Execution Layer

The execution layer compiles a symbolic `GradientFlow` (see [grammar.md](grammar.md)) into a concrete `AbstractMCMC.AbstractSampler` that runs on any target implementing `LogDensityProblems.jl` or directly on `Turing.jl` (`DynamicPPL.Model`) models (see [supported_models.md](supported_models.md)).

---

## `GeometricSampler`

```julia
GeometricSampler(
    flow::GradientFlow;
    dt::Real = 0.01,
    n_particles::Int = 50,
    ess_threshold::Real = 0.5,
    representation::Union{Nothing,AbstractRepresentation} = nothing,
    integrator::Union{Nothing,AbstractIntegrator} = nothing,
    ad = nothing,
)
```

`GeometricSampler` is an `AbstractMCMC.AbstractSampler` with fields `flow`, `representation`, `integrator`, and `ad`.

When `representation` or `integrator` is left as `nothing`, defaults are inferred automatically from the geometry AST:

- **Representation**: `WeightedParticles(n_particles; ess_threshold)` if `FisherRao` appears anywhere in `flow.geometry`, otherwise `ParticleCloud(n_particles)`.
- **Integrator**: `Strang(dt)` if `flow.geometry isa SumGeometry`, otherwise `ForwardEuler(dt)`.

### State, Initialization & Transitions

Sampling initializes a `ParticleState` with `d × N` particles and uniform log-weights (`-log(N)`):

- By default (`initial_params=nothing`), particles are drawn i.i.d. from $\mathcal{N}(0, I_d)$ (`randn(rng, d, N)`).
- When `initial_params` (a length-$d$ vector) is provided, a single-particle sampler (`N == 1`) starts exactly at `initial_params`, while a multi-particle sampler (`N > 1`) initializes a jittered cloud `initial_params .+ 0.1 .* randn(rng, d, N)`.

Each `AbstractMCMC.step` returns a `GeometricTransition`:

| Type | Fields | Description |
|---|---|---|
| `ParticleState{T}` | `particles::Matrix{T}`, `logweights::Vector{T}`, `step::Int` | Mutable internal state (`d × N` particles, normalized log-weights) |
| `GeometricTransition{T}` | `particles::Matrix{T}`, `logweights::Vector{T}`, `ess::T` | Snapshot recorded at each step, including effective sample size |

For single-particle states (`N == 1`), `ParticleState` also implements `AbstractMCMC.getparams`, `AbstractMCMC.setparams!!`, and `AbstractMCMC.getstats` (returning `(ess=...,)`), enabling interoperability with `Turing.externalsampler` and `Gibbs` (see [supported_models.md](supported_models.md)).

---

## Representations (`AbstractRepresentation`)

| Type | Constructor | Behavior |
|---|---|---|
| `ParticleCloud` | `ParticleCloud(n_particles)` | Equal-weight particle cloud |
| `WeightedParticles` | `WeightedParticles(n_particles; ess_threshold=0.5)` | Weighted particles; triggers systematic resampling when $\mathrm{ESS} < \text{ess\_threshold} \cdot N$ |

---

## Integrators (`AbstractIntegrator`)

| Type | Constructor | Behavior |
|---|---|---|
| `ForwardEuler` | `ForwardEuler(dt)` | Single-step explicit update with step size `dt` |
| `LieTrotter` | `LieTrotter(dt)` | Sequential first-order operator splitting over terms of a `SumGeometry` |
| `Strang` | `Strang(dt)` | Symmetric composition over terms of a `SumGeometry`, using `ForwardEuler` substeps |

`Strang` advances the leading terms by half steps, the last term by a full step, and the leading terms again in reverse order by half steps. Classical Strang splitting is second-order for sufficiently smooth deterministic flows with exact (or at least second-order accurate) subflow integration. The current implementation uses `ForwardEuler` for each substep, so the symmetric arrangement does not in general provide second-order accuracy; for smooth deterministic Euler subflows the global order is generally one. Stochastic convergence order requires a separate analysis.

For `ScaledGeometry(α, G)`, the step size passed to `G` is scaled to `α * dt`.

---

## Derivative Requirements & Automatic Differentiation

Each geometry declares the derivative order it requires via `required_order`:

| Order | Meaning | Geometries / Preconditioners |
|---|---|---|
| `0` | Log-density only | `FisherRao`, `Constrain`, `MatrixPreconditioner`, `CovPreconditioner` |
| `1` | Gradient $\nabla \log \pi$ | `Wasserstein`, `Stein` |
| `2` | Hessian $\nabla^2 \log \pi$ | `Newton` |

Compound geometries propagate requirements automatically (`max` for `SumGeometry` and `PreconditionedGeometry`, and forwarding for `ScaledGeometry`, `ProjectedGeometry`, and `Constrained`).

Before the first step, `check_capabilities(ℓ, flow, ad)` verifies that `LogDensityProblems.capabilities(ℓ)` meets `required_order(flow.geometry)`. If the target's capability order is too low and `ad === nothing`, an `ArgumentError` is thrown.

When the target does not natively provide the required derivative order, `DifferentiationInterface.jl` computes gradients and/or Hessians using the backend passed to `ad=...`.

---

## Implemented Dynamics

### Wasserstein (`Wasserstein()`)

Unadjusted Langevin Algorithm (ULA):

$$x_i \leftarrow x_i + \Delta t\,\nabla \log \pi(x_i) + \sqrt{2\Delta t}\,\xi_i, \qquad \xi_i \sim \mathcal{N}(0, I_d)$$

### Fisher–Rao (`FisherRao()`)

Fisher–Rao gradient flow of $\mathrm{KL}(\rho \,\|\, \pi)$, $\partial_t \rho = -\rho\,(f - \mathbb{E}_\rho f)$ with $f = \log(\rho/\pi)$. On weighted particles, followed by normalisation (which removes $\mathbb{E}_\rho f$):

$$\log w_i \leftarrow \log w_i + \Delta t\,\big(\log \pi(x_i) - \log \hat\rho(x_i)\big), \qquad \log w_i \leftarrow \log w_i - \operatorname{logsumexp}(\log w)$$

$\hat\rho$ is a weighted Gaussian kernel density estimate with an isotropic Silverman bandwidth. Its kernel centres are shrunk towards the weighted mean so the estimate keeps the weighted sample variance. The cost per step is $O(N^2 d)$, and the estimate degrades as $d$ grows. With a single particle the step is the identity.

When using `WeightedParticles`, systematic resampling is performed whenever $\mathrm{ESS} = \left(\sum_i w_i^2\right)^{-1} < \text{ess\_threshold} \cdot N$, resetting log-weights to $-\log N$.

### Stein (`Stein(kernel)`)

Stein Variational Gradient Descent (SVGD):

$$x_i \leftarrow x_i + \Delta t \sum_{j=1}^{N} w_j \Big( k(x_j, x_i)\nabla \log \pi(x_j) + \nabla_{x_j} k(x_j, x_i) \Big)$$

Supported kernels:

| Kernel | Bandwidth $h^2$ |
|---|---|
| `MedianRBF()` | Per-step median heuristic: $\max\!\left(\frac{\mathrm{median}(\|x_i - x_j\|^2)}{2\log(N + 1)},\, 10^{-6}\right)$ |
| `SqExponentialKernel()` (`RBFKernel()`) | Fixed unit lengthscale ($h^2 = 1.0$) |

### Bures–Wasserstein Projection (`Wasserstein() ↓ Q`)

Deterministic variational inference on `ParticleState` obtained by $L^2(\rho)$-projecting the Wasserstein gradient onto affine velocity fields $v(x) = b + S(x - \hat\mu)$:

$$(v_\rho, r_\rho) = (-\Pi_\rho g_\rho,\, 0)$$

Given weighted particles $\{(x_j, w_j)\}_{j=1}^N$ with empirical mean $\hat\mu = \sum_j w_j x_j$, empirical covariance $\hat\Sigma = \sum_j w_j (x_j - \hat\mu)(x_j - \hat\mu)^\top$, and cross-covariance $C = \sum_j w_j (x_j - \hat\mu)\nabla \log \pi(x_j)^\top$:

- **`Wasserstein() ↓ FullRankGaussian()`**:
  $$b = \sum_{j=1}^{N} w_j \nabla \log \pi(x_j), \qquad S = \hat\Sigma^{-1} + \frac{1}{2}\big(\hat\Sigma^{-1} C + C^\top \hat\Sigma^{-1}\big)$$
- **`Wasserstein() ↓ MeanFieldGaussian()`**:
  $$b = \sum_{j=1}^{N} w_j \nabla \log \pi(x_j), \qquad S_{ii} = \frac{1 + c_i}{\max(\hat\sigma_i^2, \epsilon)}, \quad c_i = \sum_{j=1}^N w_j (x_{ij} - \hat\mu_i)\,\partial_i \log \pi(x_j)$$

Particles are updated deterministically via:

$$x_j \leftarrow x_j + \Delta t\,\big(b + S(x_j - \hat\mu)\big)$$

which induces the exact Bures–Wasserstein geodesic step $\hat\mu' = \hat\mu + \Delta t\,b$, $\hat\Sigma' = (I + \Delta t\,S)\hat\Sigma(I + \Delta t\,S)^\top$ and composes naturally with `FisherRao()` via `Strang` / `LieTrotter` splitting.

### Wasserstein Newton (`Newton() * Wasserstein()`)

Deterministic second-order Wasserstein Newton flow with affine models (Algorithm 2 of Wang & Li, *Information Newton's Flow*):

$$(v_\rho^{\mathrm{N}}, r_\rho) = (v_\rho^{\mathrm{N}},\, 0), \qquad \mathrm{H}_\rho v_\rho^{\mathrm{N}} = -g_\rho$$

1. Estimates the particle score $\xi_k(x_n) \approx \nabla \log \rho_k(x_n)$ via an RBF KDE score estimator with median-heuristic bandwidth, giving $v_n = -\nabla \log \pi(x_n) + \xi_k(x_n)$.
2. Assembles the $2d \times 2d$ regularized Wasserstein Hessian $\mathbf{H}_k$ (with $H_{\text{reg}}(x_n) = -\nabla^2 \log \pi(x_n) + \epsilon I$) and $2d$ vector $u_k$, weighted by $w_n$:
   $$\mathbf{H}_k = \begin{bmatrix} I + \sum_n w_n \operatorname{diag}(x_n) H_{\text{reg}}(x_n) \operatorname{diag}(x_n) & \sum_n w_n \operatorname{diag}(x_n) H_{\text{reg}}(x_n) \\ \sum_n w_n H_{\text{reg}}(x_n) \operatorname{diag}(x_n) & \sum_n w_n H_{\text{reg}}(x_n) \end{bmatrix}, \qquad u_k = \begin{bmatrix} \sum_n w_n \operatorname{diag}(x_n) v_n \\ \sum_n w_n v_n \end{bmatrix}$$
3. Solves $\mathbf{H}_k [s_k; b_k] = -u_k$ (with SPD eigenvalue regularization) and updates particles deterministically:
   $$x_n \leftarrow x_n + \Delta t\,\big(\operatorname{diag}(s_k) x_n + b_k\big)$$

Because empirical sums are weighted by `exp.(state.logweights)`, `(Newton() * Wasserstein()) ⊕ α * FisherRao()` composes automatically via operator splitting.

### Stein Variational Newton (`Newton() * Stein(kernel)`)

Block-diagonal Stein Variational Newton (SVN):

$$H_{\text{SVN}}(x_i) = \sum_{j=1}^{N} w_j \Big( k(x_j, x_i)^2 H_j + \nabla_{x_j} k(x_j, x_i)\nabla_{x_j} k(x_j, x_i)^\top \Big)$$

$$x_i \leftarrow x_i + \Delta t\,H_{\text{SVN}}(x_i)^{-1}\phi^*(x_i)$$

where $H_j = -\nabla^2 \log \pi(x_j)$ and $H_{\text{SVN}}(x_i)$ is SPD-regularized via eigenvalue clamping (`min_eig = 1e-4`).

---

## Domain Constraints

Separate from variational projection (`↓`), particles can be constrained to feasible domains using `AbstractConstraint` types:

| Constraint | Constructor | Domain |
|---|---|---|
| `BoxConstraint` | `BoxConstraint(lower, upper)` | Elementwise box $[l, u]$ |
| `SimplexConstraint` | `SimplexConstraint()` | Probability simplex $\{x \ge 0,\; \sum_i x_i = 1\}$ (Duchi et al., 2008) |
| `BallConstraint` | `BallConstraint(radius)` or `BallConstraint(center, radius)` | Euclidean ball $\|x - c\|_2 \le r$ |
| `CustomConstraint` | `CustomConstraint(project!)` | Arbitrary domain via in-place `project!(x)` |

Constraints integrate into the geometry AST in two ways:

- `Constrained(geometry, constraint)` — executes one step of `geometry`, then projects all particles onto `constraint`.
- `Constrain(constraint)` — pure constraint projection step (`required_order = 0`), composable inside `SumGeometry` (e.g., `Wasserstein() ⊕ Constrain(SimplexConstraint())`).

---

## Examples

```julia
using Random, AbstractMCMC, LogDensityProblems
using GeometricInference

rng = MersenneTwister(42)
model = AbstractMCMC.LogDensityModel(target) # implements LogDensityProblems

# 1. Unadjusted Langevin (Wasserstein)
ula = GeometricSampler(GradientFlow(Wasserstein()); dt=0.05, n_particles=50)
chain_ula = AbstractMCMC.sample(rng, model, ula, 200; progress=false)

# 2. Wasserstein–Fisher–Rao (automatically selects WeightedParticles + Strang splitting)
wfr = GeometricSampler(
    GradientFlow(Wasserstein() ⊕ 0.5 * FisherRao());
    dt=0.05, n_particles=100, ess_threshold=0.5,
)
chain_wfr = AbstractMCMC.sample(rng, model, wfr, 200; progress=false)

# 3. Stein Variational Gradient Descent with median-heuristic RBF kernel
svgd = GeometricSampler(GradientFlow(Stein(MedianRBF())); dt=0.1, n_particles=50)
chain_svgd = AbstractMCMC.sample(rng, model, svgd, 100; progress=false)

# 4. Bures–Wasserstein Variational Inference on ParticleState
bw_vi = GeometricSampler(
    GradientFlow(Wasserstein() ↓ FullRankGaussian());
    dt=0.05, n_particles=100,
)
chain_vi = AbstractMCMC.sample(rng, model, bw_vi, 200; progress=false)

# 5. Wasserstein Newton & Stein Variational Newton (requires order-2 target or `ad=...`)
wn = GeometricSampler(GradientFlow(Newton() * Wasserstein()); dt=0.2, n_particles=80)
chain_wn = AbstractMCMC.sample(rng, model, wn, 60; progress=false)

svn = GeometricSampler(GradientFlow(Newton() * Stein(MedianRBF())); dt=0.2, n_particles=50)
chain_svn = AbstractMCMC.sample(rng, model, svn, 80; progress=false)

# 6. Constrained sampling on the probability simplex
simplex_flow = GradientFlow(Constrained(Wasserstein(), SimplexConstraint()))
sampler_simplex = GeometricSampler(simplex_flow; dt=0.02, n_particles=50)
chain_simplex = AbstractMCMC.sample(rng, model, sampler_simplex, 100; progress=false)
```
