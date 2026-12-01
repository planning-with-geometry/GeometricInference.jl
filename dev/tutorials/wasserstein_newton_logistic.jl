# # Ordinary Wasserstein vs. Wasserstein Newton on Bayesian Logistic Regression
#
# In this tutorial we compare ordinary Wasserstein gradient flow (`Wasserstein()`)
# against Wasserstein Newton flow (`Newton() * Wasserstein()`) on a 2D Bayesian
# logistic regression model with an **unstandardized** covariate.
#
# When a covariate has a large scale (here $x_i \sim \mathcal{N}(0, 15^2)$), the
# posterior is strongly anisotropic: the curvature along the slope $\beta_1$ is
# orders of magnitude larger than along the intercept $\beta_0$.
#
# - **Ordinary Wasserstein** (overdamped Langevin) is bottlenecked by the stiffest
#   direction ($\beta_1$), forcing a tiny step size that mixes slowly along $\beta_0$.
# - **Wasserstein Newton** preconditions the transport by the target Hessian,
#   rescaling each direction automatically and converging in far fewer steps.

using GeometricInference
using Turing
using AbstractMCMC
using ADTypes: AutoForwardDiff
using Distributions
using LogExpFunctions: logistic, log1pexp, logsumexp
using LinearAlgebra
using Statistics
using Random
using CairoMakie

# ## 1. Generate Synthetic Data (Unstandardized Covariate)

rng = MersenneTwister(42)

N_obs = 256
β₀_true = -0.8
β₁_true = 0.15

x_data = randn(rng, N_obs) .* 15.0
p_true = logistic.(β₀_true .+ β₁_true .* x_data)
y_data = [rand(rng) < p ? 1 : 0 for p in p_true]

# ## 2. Define the Turing Model

@model function bayesian_logistic(x, y)
    β₀ ~ Normal(0.0, 3.0)
    β₁ ~ Normal(0.0, 1.0)
    for i in eachindex(y)
        y[i] ~ BernoulliLogit(β₀ + β₁ * x[i])
    end
end

model = bayesian_logistic(x_data, y_data)

# ## 3. Exact 2D Posterior on a Grid (Ground Truth)
#
# Because the model is 2D, we can evaluate the exact unnormalized log-posterior
# on a dense grid to obtain exact contours, marginals, means, and standard deviations.

function log_unnorm_posterior(β₀, β₁, x, y)
    lp = logpdf(Normal(0.0, 3.0), β₀) + logpdf(Normal(0.0, 1.0), β₁)
    for i in eachindex(y)
        η = β₀ + β₁ * x[i]
        lp += y[i] * η - log1pexp(η)
    end
    return lp
end

β₀_grid = range(-2.5, 1.0; length=200)
β₁_grid = range(0.0, 0.35; length=200)
dβ₀ = step(β₀_grid)
dβ₁ = step(β₁_grid)

log_Z_grid = [log_unnorm_posterior(b0, b1, x_data, y_data) for b0 in β₀_grid, b1 in β₁_grid]
log_norm = logsumexp(log_Z_grid) + log(dβ₀ * dβ₁)
post_grid = exp.(log_Z_grid .- log_norm)

# Exact marginals
marg_β₀ = vec(sum(post_grid; dims=2)) .* dβ₁
marg_β₁ = vec(sum(post_grid; dims=1)) .* dβ₀

# Exact posterior mean and standard deviations
μ_exact = [
    sum(β₀_grid .* marg_β₀) * dβ₀,
    sum(β₁_grid .* marg_β₁) * dβ₁,
]
σ_exact = [
    sqrt(sum((β₀_grid .- μ_exact[1]) .^ 2 .* marg_β₀) * dβ₀),
    sqrt(sum((β₁_grid .- μ_exact[2]) .^ 2 .* marg_β₁) * dβ₁),
]

println("Exact posterior mean: ", round.(μ_exact; digits=4))
println("Exact posterior std:  ", round.(σ_exact; digits=4))

# ## 4. Configure Samplers and Run Per-Step Diagnostics
#
# Ordinary Wasserstein requires a small step size (`dt = 5e-4`) to remain stable
# along the high-curvature $\beta_1$ direction. Wasserstein Newton preconditions
# by the Hessian and can safely take much larger steps (`dt = 0.1`).

n_particles = 150
n_steps = 80
ad = AutoForwardDiff()

sampler_w = GeometricSampler(
    GradientFlow(Wasserstein());
    dt=5e-4,
    n_particles=n_particles,
    ad=ad,
)

sampler_wn = GeometricSampler(
    GradientFlow(Newton() * Wasserstein());
    dt=0.1,
    n_particles=n_particles,
    ad=ad,
)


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

X_w, mean_err_w, std_err_w = run_with_diagnostics(
    MersenneTwister(100), model, sampler_w, n_steps, μ_exact, σ_exact
)
X_wn, mean_err_wn, std_err_wn = run_with_diagnostics(
    MersenneTwister(100), model, sampler_wn, n_steps, μ_exact, σ_exact
)

# ## 5. Visualize 2D Posterior Contours & Particle Clouds

fig_2d = Figure(size=(900, 400))

for (col_idx, (title_str, X_mat, col)) in enumerate([
    ("Ordinary Wasserstein (dt = 5e-4)", X_w, :steelblue),
    ("Wasserstein Newton (dt = 0.05)", X_wn, :darkorange),
])
    ax = Axis(
        fig_2d[1, col_idx];
        title=title_str,
        xlabel="β₀ (intercept)",
        ylabel="β₁ (slope)",
    )
    contour!(ax, β₀_grid, β₁_grid, post_grid; levels=8, color=(:black, 0.55), linewidth=1.2)
    scatter!(ax, X_mat[1, :], X_mat[2, :]; color=(col, 0.65), markersize=7, label="Particles")
    scatter!(ax, [μ_exact[1]], [μ_exact[2]]; color=:red, marker=:star5, markersize=16, label="Exact mean")
    xlims!(ax, -2.5, 1.0)
    ylims!(ax, 0.0, 0.35)
    axislegend(ax; position=:rt)
end

fig_2d

# ## 6. Marginal Posterior Densities

fig_marg = Figure(size=(850, 580))

param_info = [
    (1, "β₀ (intercept)", β₀_grid, marg_β₀),
    (2, "β₁ (slope)", β₁_grid, marg_β₁),
]

for (row_idx, (method_name, X_mat, col)) in enumerate([
    ("Wasserstein", X_w, :steelblue),
    ("Wasserstein Newton", X_wn, :darkorange),
])
    for (col_idx, (dim, pname, grid, exact_dens)) in enumerate(param_info)
        ax = Axis(
            fig_marg[row_idx, col_idx];
            title="$(method_name): $(pname)",
            xlabel=pname,
            ylabel="Density",
        )
        hist!(ax, X_mat[dim, :]; normalization=:pdf, bins=18, color=(col, 0.6), label=method_name)
        lines!(ax, grid, exact_dens; color=:black, linewidth=2.2, label="Exact")
        xlims!(ax, first(grid), last(grid))
        axislegend(ax; position=:rt)
    end
end

fig_marg

# ## 7. Per-Step Convergence Comparison

steps = 1:n_steps
fig_conv = Figure(size=(850, 360))

ax1 = Axis(
    fig_conv[1, 1];
    title="Standardized Mean Error vs. Step",
    xlabel="Step",
    ylabel="‖(μ̂ − μ) / σ‖₂",
    yscale=log10,
)
lines!(ax1, steps, mean_err_w; color=:steelblue, linewidth=2.2, label="Wasserstein")
lines!(ax1, steps, mean_err_wn; color=:darkorange, linewidth=2.2, label="Wasserstein Newton")
axislegend(ax1; position=:rt)

ax2 = Axis(
    fig_conv[1, 2];
    title="Relative Std Error vs. Step",
    xlabel="Step",
    ylabel="‖(σ̂ − σ) / σ‖₂",
    yscale=log10,
)
lines!(ax2, steps, std_err_w; color=:steelblue, linewidth=2.2, label="Wasserstein")
lines!(ax2, steps, std_err_wn; color=:darkorange, linewidth=2.2, label="Wasserstein Newton")
axislegend(ax2; position=:rt)

fig_conv
