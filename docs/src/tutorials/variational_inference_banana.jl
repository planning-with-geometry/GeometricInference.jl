# # Compositional Variational Inference on a Nonlinear Sensor Model
#
# Standard Gaussian variational inference (VI) is fast and structured, but it
# can only approximate the target posterior with an ellipsoid. When the
# posterior has strong nonlinear curvature, a purely Gaussian approximation
# either misses the tails or smears probability mass into low-density regions.
#
# In this tutorial we use `GeometricInference.jl`'s **compositional grammar**
# to build and compare three variational and hybrid particle flows on a 2D
# nonlinear quadratic sensor model:
#
# $$\theta_1, \theta_2 \sim \mathcal{N}(0, 2^2), \qquad
#   y_i \sim \mathcal{N}\!\left(\theta_2 - b\,\theta_1^2,\; \sigma^2\right).$$
#
# Because the observations only constrain the nonlinear combination
# $\theta_2 - b\,\theta_1^2$, the posterior concentrates along a **curved
# banana-shaped ridge**.
#
# We compare three flows constructed from the same building blocks:
# 1. **Bures–Wasserstein VI (BW-VI):**
#    `Wasserstein() ↓ FullRankGaussian()` — projects the Wasserstein gradient
#    flow onto the Gaussian submanifold.
# 2. **BW-VI ⊕ SVGD:**
#    `(Wasserstein() ↓ FullRankGaussian()) ⊕ 0.5 * Stein(MedianRBF())` —
#    combines global Gaussian transport with nonparametric Stein Variational
#    Gradient Descent so particles can bend along the ridge.
# 3. **BW-VI ⊕ Newton–Stein (SVN):**
#    `(Wasserstein() ↓ FullRankGaussian()) ⊕ 0.5 * (Newton() * Stein(MedianRBF()))` —
#    preconditions the Stein flow with local curvature information.

using GeometricInference
using Turing
using AbstractMCMC
using ADTypes: AutoForwardDiff
using Distributions
using LogExpFunctions: logsumexp
using LinearAlgebra
using Statistics
using Random
using CairoMakie

# ## 1. Generate Synthetic Observations
#
# We fix the curvature parameter $b = 0.3$ and observation noise $\sigma = 0.6$,
# and observe five scalar sensor measurements.

rng = MersenneTwister(42)

b_true = 0.3
σ_obs = 0.6
y_obs = [0.2, -0.3, 0.5, 0.1, -0.1]

# ## 2. Define the Turing Model
#
# `GeometricInference.jl` works directly with any `Turing.jl` model via the
# `LogDensityProblems` interface.

@model function quadratic_sensor(y; b=0.3, σ=0.6)
    θ₁ ~ Normal(0.0, 2.0)
    θ₂ ~ Normal(0.0, 2.0)
    for i in eachindex(y)
        y[i] ~ Normal(θ₂ - b * θ₁^2, σ)
    end
end

model = quadratic_sensor(y_obs; b=b_true, σ=σ_obs)

# ## 3. Exact 2D Posterior on a Grid (Ground Truth)
#
# Since the parameter space is 2D, we can evaluate the unnormalized log-density
# on a dense grid and normalize it numerically. This gives us exact reference
# contours, posterior means, and marginal standard deviations for benchmarking.

function log_unnorm_posterior(θ₁, θ₂, y, b, σ)
    lp = logpdf(Normal(0.0, 2.0), θ₁) + logpdf(Normal(0.0, 2.0), θ₂)
    for yi in y
        lp += logpdf(Normal(θ₂ - b * θ₁^2, σ), yi)
    end
    return lp
end

θ₁_grid = range(-4.5, 4.5; length=200)
θ₂_grid = range(-1.5, 5.0; length=200)
d1 = step(θ₁_grid)
d2 = step(θ₂_grid)

log_Z = [log_unnorm_posterior(t1, t2, y_obs, b_true, σ_obs) for t1 in θ₁_grid, t2 in θ₂_grid]
post_grid = exp.(log_Z .- (logsumexp(log_Z) + log(d1 * d2)))

marg_1 = vec(sum(post_grid; dims=2)) .* d2
marg_2 = vec(sum(post_grid; dims=1)) .* d1

μ_exact = [sum(θ₁_grid .* marg_1) * d1, sum(θ₂_grid .* marg_2) * d2]
σ_exact = [
    sqrt(sum((θ₁_grid .- μ_exact[1]) .^ 2 .* marg_1) * d1),
    sqrt(sum((θ₂_grid .- μ_exact[2]) .^ 2 .* marg_2) * d2),
]

println("Exact posterior mean: ", round.(μ_exact; digits=4))
println("Exact posterior std:  ", round.(σ_exact; digits=4))

# ## 4. Configure the Three Compositional VI Samplers
#
# A few details on the grammar:
# - `↓` projects a geometry onto a variational family (`FullRankGaussian()`).
# - `⊕` forms a `SumGeometry`; `GeometricSampler` automatically selects
#   second-order `Strang(dt)` operator splitting for composite flows.
# - `*` applies a scalar weight or a preconditioner (such as `Newton()`).
#
# Because the curved ridge has steep local gradients orthogonal to the banana,
# we use a conservative step size `dt = 0.005` for stability.

n_particles = 100
n_steps = 250
dt = 0.005
ad = AutoForwardDiff()

sampler_bw = GeometricSampler(
    GradientFlow(Wasserstein() ↓ FullRankGaussian());
    dt=dt,
    n_particles=n_particles,
    ad=ad,
)

sampler_bw_svgd = GeometricSampler(
    GradientFlow((Wasserstein() ↓ FullRankGaussian()) ⊕ 0.5 * Stein(MedianRBF()));
    dt=dt,
    n_particles=n_particles,
    ad=ad,
)

sampler_bw_svn = GeometricSampler(
    GradientFlow((Wasserstein() ↓ FullRankGaussian()) ⊕ 0.5 * (Newton() * Stein(MedianRBF())));
    dt=dt,
    n_particles=n_particles,
    ad=ad,
)

# ## 5. Run the Flows and Track Per-Step Diagnostics
#
# We run all three samplers from the same random seed and record two
# dimensionless error metrics at every step:
# - **Standardized mean error:** $\|\,(\hat\mu - \mu) / \sigma\,\|_2$
# - **Relative std error:** $\|\,(\hat\sigma - \sigma) / \sigma\,\|_2$

function run_with_diagnostics(rng, model, sampler, n_steps, μ_ref, σ_ref)
    mean_err = Vector{Float64}(undef, n_steps)
    std_err = Vector{Float64}(undef, n_steps)

    transition, state = AbstractMCMC.step(rng, model, sampler)
    for k in 1:n_steps
        X = transition.particles
        μ_hat = vec(mean(X; dims=2))
        σ_hat = vec(std(X; dims=2))
        mean_err[k] = norm((μ_hat .- μ_ref) ./ σ_ref)
        std_err[k] = norm((σ_hat .- σ_ref) ./ σ_ref)
        if k < n_steps
            transition, state = AbstractMCMC.step(rng, model, sampler, state)
        end
    end
    return transition.particles, mean_err, std_err
end

X_bw, mean_err_bw, std_err_bw = run_with_diagnostics(
    MersenneTwister(101), model, sampler_bw, n_steps, μ_exact, σ_exact
)
X_svgd, mean_err_svgd, std_err_svgd = run_with_diagnostics(
    MersenneTwister(101), model, sampler_bw_svgd, n_steps, μ_exact, σ_exact
)
X_svn, mean_err_svn, std_err_svn = run_with_diagnostics(
    MersenneTwister(101), model, sampler_bw_svn, n_steps, μ_exact, σ_exact
)

for (name, X_mat) in [
    ("BW-VI", X_bw),
    ("BW-VI ⊕ SVGD", X_svgd),
    ("BW-VI ⊕ SVN", X_svn),
]
    μ_hat = round.(vec(mean(X_mat; dims=2)); digits=3)
    σ_hat = round.(vec(std(X_mat; dims=2)); digits=3)
    println(rpad(name, 14), " mean = ", μ_hat, ", std = ", σ_hat)
end

# ## 6. 2D Posterior Contours & Particle Clouds
#
# Overlaying the final particle clouds on the exact posterior contours shows
# the geometric difference between pure Gaussian VI and the hybrid flows:
# - **BW-VI** fits the best Gaussian ellipsoid to the banana, leaving particles
#   off the curved ridge.
# - **BW-VI ⊕ SVGD** and **BW-VI ⊕ Newton–Stein** allow the ensemble to bend
#   nonparametrically along the high-density ridge while retaining the fast
#   global transport of Bures–Wasserstein VI.

methods = [
    ("Bures–Wasserstein VI", X_bw, :steelblue),
    ("BW-VI ⊕ SVGD", X_svgd, :seagreen),
    ("BW-VI ⊕ Newton–Stein", X_svn, :darkorange),
]

fig_2d = Figure(size=(1150, 380))

for (col_idx, (title_str, X_mat, col)) in enumerate(methods)
    ax = Axis(
        fig_2d[1, col_idx];
        title=title_str,
        xlabel="θ₁",
        ylabel="θ₂",
    )
    contour!(ax, θ₁_grid, θ₂_grid, post_grid; levels=8, color=(:black, 0.55), linewidth=1.2)
    scatter!(ax, X_mat[1, :], X_mat[2, :]; color=(col, 0.7), markersize=7, label="Particles")
    scatter!(ax, [μ_exact[1]], [μ_exact[2]]; color=:red, marker=:star5, markersize=15, label="Exact mean")
    xlims!(ax, first(θ₁_grid), last(θ₁_grid))
    ylims!(ax, first(θ₂_grid), last(θ₂_grid))
    axislegend(ax; position=:lt)
end

fig_2d

# ## 7. Per-Step Convergence Comparison
#
# Finally, we compare how quickly each flow reduces the standardized mean and
# standard deviation errors over the course of optimization.

steps = 1:n_steps
fig_conv = Figure(size=(850, 360))

ax1 = Axis(
    fig_conv[1, 1];
    title="Standardized Mean Error vs. Step",
    xlabel="Step",
    ylabel="‖(μ̂ − μ) / σ‖₂",
    yscale=log10,
)
lines!(ax1, steps, mean_err_bw; color=:steelblue, linewidth=2.2, label="BW-VI")
lines!(ax1, steps, mean_err_svgd; color=:seagreen, linewidth=2.2, label="BW-VI ⊕ SVGD")
lines!(ax1, steps, mean_err_svn; color=:darkorange, linewidth=2.2, label="BW-VI ⊕ SVN")
axislegend(ax1; position=:rt)

ax2 = Axis(
    fig_conv[1, 2];
    title="Relative Std Error vs. Step",
    xlabel="Step",
    ylabel="‖(σ̂ − σ) / σ‖₂",
    yscale=log10,
)
lines!(ax2, steps, std_err_bw; color=:steelblue, linewidth=2.2, label="BW-VI")
lines!(ax2, steps, std_err_svgd; color=:seagreen, linewidth=2.2, label="BW-VI ⊕ SVGD")
lines!(ax2, steps, std_err_svn; color=:darkorange, linewidth=2.2, label="BW-VI ⊕ SVN")
axislegend(ax2; position=:rt)

fig_conv

# ## Summary
#
# - Pure **Bures–Wasserstein VI** (`Wasserstein() ↓ FullRankGaussian()`)
#   rapidly captures the global location and scale, but is limited to an
#   elliptical approximation.
# - Composing it with **Stein** or **Newton–Stein** flows via `⊕` lets the
#   particles adapt to non-Gaussian curvature with a single-line change to the
#   sampler specification.
