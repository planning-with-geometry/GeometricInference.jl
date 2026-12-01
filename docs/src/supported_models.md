# Supported Models

`GeometricInference.jl` executes `GeometricSampler` against two model interfaces:

1. **`LogDensityProblems.jl`** (via `AbstractMCMC.LogDensityModel`) — for custom log-densities, benchmarks, and any package exposing the `LogDensityProblems` interface.
2. **`Turing.jl` / `DynamicPPL.jl` (0.49+)** — via the `GeometricInferenceTuringExt` package extension, supporting both direct multi-particle sampling (`sample(model, sampler, n_steps)`) and single-particle `externalsampler` / `Gibbs` integration.

| Interface | Entry Point | Multi-Particle | Constrained Parameters | Return Type |
|---|---|---|---|---|
| `LogDensityProblems` | `AbstractMCMC.sample(rng, LogDensityModel(target), sampler, n_steps)` | Yes | Manual (or via `Constrained` / `Constrain`) | `Vector{GeometricTransition}` |
| `Turing` (direct) | `sample(rng, model, sampler, n_steps)` | Yes | Automatic (`DynamicPPL.LinkAll()`) | `VNChain` (or requested `chain_type`) |
| `Turing` (`externalsampler`) | `sample(rng, model, externalsampler(sampler), n_steps)` | Single-particle only (`n_particles=1`) | Automatic | `VNChain` (or requested `chain_type`) |

---

## 1. Using `LogDensityProblems.jl`

Any type implementing the `LogDensityProblems.jl` interface can be wrapped in `AbstractMCMC.LogDensityModel` and sampled with `GeometricSampler`.

### Required Interface & Derivative Orders

`GeometricSampler` checks `LogDensityProblems.capabilities(target)` against `required_order(flow.geometry)` before the first step (see [execution.md](execution.md#derivative-requirements--automatic-differentiation)):

- **`LogDensityOrder{0}()`**: implement `dimension(target)` and `logdensity(target, x)`.
  - Sufficient natively for `FisherRao()`.
  - For order-1 (`Wasserstein`, `Stein`) or order-2 (`Newton`) flows, pass an AD backend via `ad=...` (any `DifferentiationInterface.jl` / `ADTypes` backend, e.g. `AutoForwardDiff()`).
- **`LogDensityOrder{1}()`**: additionally implement `logdensity_and_gradient(target, x)`.
  - Sufficient natively for `Wasserstein()`, `Stein(...)`, and `Wasserstein() ↓ Q`.
- **`LogDensityOrder{2}()`**: additionally implement `logdensity_gradient_and_hessian(target, x)`.
  - Sufficient natively for `Newton() * Wasserstein()` and `Newton() * Stein(...)`.

If the target's capability order is lower than required and `ad === nothing`, `check_capabilities` throws an `ArgumentError`.

### Example: Custom `LogDensityProblems` Target

```julia
using Random, LinearAlgebra
using AbstractMCMC, LogDensityProblems, ADTypes, ForwardDiff
using GeometricInference

struct CorrelatedGaussian
    μ::Vector{Float64}
    Σ_inv::Matrix{Float64}
end

LogDensityProblems.dimension(p::CorrelatedGaussian) = length(p.μ)
LogDensityProblems.capabilities(::Type{CorrelatedGaussian}) =
    LogDensityProblems.LogDensityOrder{1}()

function LogDensityProblems.logdensity(p::CorrelatedGaussian, x)
    r = x .- p.μ
    return -0.5 * dot(r, p.Σ_inv, r)
end

function LogDensityProblems.logdensity_and_gradient(p::CorrelatedGaussian, x)
    r = x .- p.μ
    g = -(p.Σ_inv * r)
    return -0.5 * dot(r, p.Σ_inv, r), g
end

target = CorrelatedGaussian([2.0, -1.0], inv([1.0 0.6; 0.6 1.0]))
model = AbstractMCMC.LogDensityModel(target)
rng = MersenneTwister(42)

# Order-1 flow uses native `logdensity_and_gradient`
sampler = GeometricSampler(
    GradientFlow(Stein(MedianRBF()));
    dt=0.1,
    n_particles=80,
)
transitions = AbstractMCMC.sample(rng, model, sampler, 150; progress=false)

# Inspect the final particle cloud (d × N matrix)
final = last(transitions)
particles = final.particles          # 2 × 80
weights = exp.(final.logweights)     # length 80, sums to 1
posterior_mean = particles * weights
```

For an order-0 target (no analytic gradient) or an order-2 flow (e.g. `Newton() * Wasserstein()`), pass `ad=AutoForwardDiff()`:

```julia
wn_sampler = GeometricSampler(
    GradientFlow(Newton() * Wasserstein());
    dt=0.2,
    n_particles=80,
    ad=AutoForwardDiff(),
)
transitions_wn = AbstractMCMC.sample(rng, model, wn_sampler, 60; progress=false)
```

### Custom Initialization

Pass `initial_params` (a length-$d$ vector) to `AbstractMCMC.sample`:

```julia
transitions = AbstractMCMC.sample(
    rng, model, sampler, 150;
    initial_params=[0.0, 0.0],
    progress=false,
)
```

- When `n_particles == 1`, the single particle starts exactly at `initial_params`.
- When `n_particles > 1`, particles are initialized as `initial_params .+ 0.1 .* randn(rng, d, N)`.

---

## 2. Using `Turing.jl` (0.49+ / `DynamicPPL` / `FlexiChains`)

When `Turing` is loaded alongside `GeometricInference`, the `GeometricInferenceTuringExt` package extension is activated automatically.

### Direct Sampling: `sample(model, GeometricSampler(...), n_steps)`

Direct sampling is the recommended way to run multi-particle flows (ULA ensembles, SVGD, WFR, Bures–Wasserstein VI, Newton flows) on Turing models.

#### How It Works

1. **Automatic unconstrained linking**: `GeometricInferenceTuringExt` builds a `DynamicPPL.LogDensityFunction` with `DynamicPPL.LinkAll()` and `adtype=sampler.ad`. Constrained priors (such as `InverseGamma`, `Exponential`, `Beta`, `Dirichlet`, or `LKJ`) are mapped to unconstrained $\mathbb{R}^d$ automatically.
2. **Particle evolution**: The flow runs for `n_steps` iterations in unconstrained space.
3. **Resampling for weighted flows**: For `WeightedParticles` (e.g. flows containing `FisherRao()`), the final particle ensemble is systematically resampled by default (`resample=true`) before bundling so that chain means and quantiles are unbiased. Pass `resample=false` to keep the raw particles and log-weights.
4. **Back-transformation & chain bundling**: Each particle in the final ensemble is mapped back to constrained model space via `DynamicPPL.InitFromVector` and `DynamicPPL.ParamsWithStats` (recording `logweight` and `ess` in the chain statistics), then bundled into Turing's chain type (`VNChain` by default, or `MCMCChains.Chains` when `chain_type=MCMCChains.Chains`).

#### Example: Constrained Turing Model

```julia
using Random, Turing, ADTypes, ForwardDiff
using GeometricInference

@model function normal_unknown_var(y)
    μ ~ Normal(0.0, 5.0)
    σ ~ Exponential(1.0)
    for i in eachindex(y)
        y[i] ~ Normal(μ, σ)
    end
end

rng = MersenneTwister(42)
y = randn(rng, 30) .+ 3.0
model = normal_unknown_var(y)

# 1. Stein Variational Gradient Descent (SVGD)
svgd = GeometricSampler(
    GradientFlow(Stein(MedianRBF()));
    dt=0.1,
    n_particles=60,
    ad=AutoForwardDiff(),
)
chain_svgd = sample(rng, model, svgd, 150; progress=false)

# 2. Wasserstein–Fisher–Rao (automatically uses WeightedParticles + Strang splitting)
wfr = GeometricSampler(
    GradientFlow(Wasserstein() ⊕ 0.5 * FisherRao());
    dt=0.05,
    n_particles=80,
    ess_threshold=0.5,
    ad=AutoForwardDiff(),
)
chain_wfr = sample(rng, model, wfr, 200; progress=false)

# Keep raw weights instead of resampling at the end
chain_wfr_raw = sample(rng, model, wfr, 200; resample=false, progress=false)
```

#### Initialization in Turing

`initial_params` accepts:

- `DynamicPPL.InitFromPrior()` (default) — initializes particles from $\mathcal{N}(0, I_d)$ in linked space.
- Any `DynamicPPL.AbstractInitStrategy` (e.g. `InitFromParams((; μ=2.0, σ=1.0))`) — links the initial point to unconstrained space and jitters the particle cloud around it.
- A raw unconstrained `AbstractVector` of length $d$.

### Single-Particle Mode: `externalsampler` & `Gibbs`

When `n_particles=1`, `ParticleState` implements `AbstractMCMC.getparams`, `AbstractMCMC.setparams!!`, and `AbstractMCMC.getstats`. This allows `GeometricSampler` to plug into `Turing.externalsampler` (and therefore into `Gibbs` samplers) as a standard single-chain MCMC kernel:

```julia
ula_single = GeometricSampler(
    GradientFlow(Wasserstein());
    dt=0.02,
    n_particles=1,
    ad=AutoForwardDiff(),
)
chain_ext = sample(rng, model, externalsampler(ula_single), 1000; progress=false)
```

> **Note**: Calling `externalsampler` with `n_particles > 1` will throw an `ArgumentError` from `getparams` / `setparams!!`. Use direct `sample(model, sampler, n_steps)` for multi-particle flows.
