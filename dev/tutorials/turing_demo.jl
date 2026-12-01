# # Bayesian Linear Regression with Turing.jl
#
# In this tutorial, we fit a minimal Bayesian linear regression model in `Turing.jl`
# using three different particle flows from `GeometricInference.jl`—**SVGD**,
# **Wasserstein–Fisher–Rao (WFR)**, and **Wasserstein (ULA)**—and visualize the
# posterior samples with `CairoMakie.jl`.

using Random
using Statistics
using Turing
using ADTypes
using ForwardDiff
using GeometricInference
using CairoMakie

CairoMakie.activate!(; type="png") #hide

# ## 1. Synthetic Data & Turing Model
#
# We generate 40 observations from $y_i = \alpha + \beta x_i + \epsilon_i$
# with $\alpha = 1.5$, $\beta = 2.0$, and $\sigma = 0.6$.

rng = MersenneTwister(42)
α_true, β_true, σ_true = 1.5, 2.0, 0.6

x = range(-2.0, 2.0; length=40) |> collect
y = α_true .+ β_true .* x .+ σ_true .* randn(rng, length(x))

@model function bayesian_regression(x, y)
    α ~ Normal(0.0, 5.0)
    β ~ Normal(0.0, 5.0)
    σ ~ Exponential(1.0)
    for i in eachindex(y)
        y[i] ~ Normal(α + β * x[i], σ)
    end
end

model = bayesian_regression(x, y);

# ## 2. Sampling with Different Geometric Flows
#
# `GeometricInference.jl` automatically links constrained parameters (like `σ > 0`)
# to unconstrained space via `DynamicPPL.LinkAll()` and maps the final particles back.

init = InitFromParams((; α=0.0, β=0.0, σ=1.0))

## 1. Stein Variational Gradient Descent (SVGD)
svgd = GeometricSampler(
    GradientFlow(Stein(MedianRBF()));
    dt=0.005,
    n_particles=80,
    ad=AutoForwardDiff(),
)
chain_svgd = sample(rng, model, svgd, 300; initial_params=init, progress=false)

## 2. Wasserstein–Fisher–Rao (WFR)
wfr = GeometricSampler(
    GradientFlow(Wasserstein() ⊕ 0.5 * FisherRao());
    dt=0.002,
    n_particles=80,
    ess_threshold=0.5,
    ad=AutoForwardDiff(),
)
chain_wfr = sample(rng, model, wfr, 400; initial_params=init, progress=false)

## 3. Wasserstein Gradient Flow (ULA particle ensemble)
ula = GeometricSampler(
    GradientFlow(Wasserstein());
    dt=0.001,
    n_particles=80,
    ad=AutoForwardDiff(),
)
chain_ula = sample(rng, model, ula, 500; initial_params=init, progress=false);

# ## 3. Comparing Posterior Samples of `(α, β)`

extract_params(ch) = (
    α = vec(ch[@varname(α)]),
    β = vec(ch[@varname(β)]),
    σ = vec(ch[@varname(σ)]),
)

res_svgd = extract_params(chain_svgd)
res_wfr  = extract_params(chain_wfr)
res_ula  = extract_params(chain_ula)

fig1 = Figure(size=(900, 320))

for (i, (name, res, col)) in enumerate([
    ("SVGD", res_svgd, :royalblue),
    ("WFR",  res_wfr,  :darkorange),
    ("ULA",  res_ula,  :seagreen),
])
    ax = Axis(
        fig1[1, i];
        title=name,
        xlabel="α (intercept)",
        ylabel=(i == 1 ? "β (slope)" : ""),
    )
    xlims!(-2.0, 4.0)
    ylims!(-2.0, 4.0)
    scatter!(ax, res.α, res.β; color=(col, 0.65), markersize=8, label="Particles")
    scatter!(ax, [α_true], [β_true]; color=:crimson, marker=:star5, markersize=16, label="True")
    i == 1 && axislegend(ax; position=:lt)
end

fig1

# ## 4. Posterior Predictive Regression Lines (SVGD)

x_grid = range(-2.2, 2.2; length=100)

fig2 = Figure(size=(650, 420))
ax = Axis(fig2[1, 1]; xlabel="x", ylabel="y", title="Posterior Predictive Fit (SVGD)")

## Draw a line for each posterior particle
for (α_s, β_s) in zip(res_svgd.α, res_svgd.β)
    lines!(ax, x_grid, α_s .+ β_s .* x_grid; color=(:royalblue, 0.12), linewidth=1.5)
end

## Posterior mean line and observed data
α_mean, β_mean = mean(res_svgd.α), mean(res_svgd.β)
lines!(ax, x_grid, α_mean .+ β_mean .* x_grid; color=:navy, linewidth=3, label="Posterior mean")
lines!(ax, x_grid, α_true .+ β_true .* x_grid; color=:crimson, linestyle=:dash, linewidth=2, label="True line")
scatter!(ax, x, y; color=:black, markersize=7, label="Observed data")

axislegend(ax; position=:lt)
fig2
