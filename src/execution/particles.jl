# Numerically stable logsumexp + ESS without extra dependencies
function _logsumexp(v::AbstractVector{T}) where {T}
    m = maximum(v)
    return m + log(sum(x -> exp(x - m), v))
end

function _normalize_logweights!(lw::Vector{T}) where {T}
    lse = _logsumexp(lw)
    lw .-= lse
    return lw
end

function _ess(lw::Vector{T}) where {T}
    return one(T) / sum(x -> exp(2x), lw)
end

function _systematic_resample!(rng::AbstractRNG, state::ParticleState{T}) where {T}
    N = length(state.logweights)
    w = exp.(state.logweights)
    cdf = cumsum(w)
    cdf[end] = one(T)
    u0 = rand(rng, T) / N
    idx = Vector{Int}(undef, N)
    j = 1
    for i in 1:N
        u = u0 + (i - 1) / N
        while cdf[j] < u && j < N
            j += 1
        end
        idx[i] = j
    end
    state.particles .= state.particles[:, idx]
    fill!(state.logweights, -log(T(N)))
    return state
end

function init_state(
    rng::AbstractRNG,
    ℓ,
    rep::Union{ParticleCloud,WeightedParticles};
    initial_params=nothing,
)
    d = LogDensityProblems.dimension(ℓ)
    N = rep.n_particles
    if isnothing(initial_params)
        X = randn(rng, d, N)
    else
        p0 = Float64.(collect(initial_params))
        length(p0) == d || throw(
            DimensionMismatch(
                "initial_params has length $(length(p0)), expected dimension $d"
            ),
        )
        X = N == 1 ? reshape(p0, d, 1) : p0 .+ 0.1 .* randn(rng, d, N)
    end
    lw = fill(-log(Float64(N)), N)
    return ParticleState(X, lw, 0)
end

# Entry point for specialized dispatch on exact GradientFlow types
function step_flow!(rng, state, flow::GradientFlow, ℓ, sampler::GeometricSampler)
    return step_geometry!(rng, state, flow.geometry, ℓ, sampler.integrator, sampler)
end

# --- Integrator dispatch for SumGeometry ---
function step_geometry!(rng, state, g::SumGeometry, ℓ, int::LieTrotter, sampler)
    for sub in g.geometries
        step_geometry!(rng, state, sub, ℓ, ForwardEuler(int.dt), sampler)
    end
    return state
end

function step_geometry!(rng, state, g::SumGeometry, ℓ, int::Strang, sampler)
    gs = g.geometries
    half = ForwardEuler(0.5 * int.dt)
    for i in 1:(length(gs) - 1)
        step_geometry!(rng, state, gs[i], ℓ, half, sampler)
    end
    step_geometry!(rng, state, gs[end], ℓ, ForwardEuler(int.dt), sampler)
    for i in (length(gs) - 1):-1:1
        step_geometry!(rng, state, gs[i], ℓ, half, sampler)
    end
    return state
end

# --- ScaledGeometry ---
function step_geometry!(rng, state, g::ScaledGeometry, ℓ, int::ForwardEuler, sampler)
    return step_geometry!(
        rng, state, g.geometry, ℓ, ForwardEuler(g.weight * int.dt), sampler
    )
end

# --- Base Geometry: Wasserstein (ULA / Langevin) ---
function step_geometry!(
    rng, state::ParticleState, ::Wasserstein, ℓ, int::ForwardEuler, sampler
)
    dt = int.dt
    noise_scale = sqrt(2 * dt)
    d, N = size(state.particles)
    for i in 1:N
        x = @view state.particles[:, i]
        grad = _grad_logdensity(ℓ, x, sampler.ad)
        @. x = x + dt * grad + noise_scale * randn(rng)
    end
    return state
end

# Log of a weighted Gaussian KDE at every particle, up to an additive constant shared by
# all particles (it cancels in the weight normalisation). The bandwidth is isotropic,
# from Silverman's rule with the effective sample size. Kernel centres are shrunk towards
# the weighted mean (West, 1993) so the estimate has the weighted sample variance. An
# unshrunk KDE adds h² to it. The flow's fixed point then has variance 1 - h², a bias
# of 15–20% for N ≈ 100–300.
function _log_kde(X::AbstractMatrix{T}, w::AbstractVector{T}) where {T}
    d, N = size(X)
    μ = X * w
    σ2 = max(sum(w[j] * sum(abs2, view(X, :, j) .- μ) for j in 1:N) / d, T(1e-12))
    neff = inv(sum(abs2, w))
    h2 = min(σ2 * (T(4) / ((d + 2) * neff))^(T(2) / (d + 4)), T(0.99) * σ2)
    shrink = sqrt(one(T) - h2 / σ2)
    C = μ .+ shrink .* (X .- μ)
    logρ = Vector{T}(undef, N)
    terms = Vector{T}(undef, N)
    for i in 1:N
        xi = view(X, :, i)
        for j in 1:N
            terms[j] = log(w[j]) - sum(abs2, xi .- view(C, :, j)) / (2h2)
        end
        logρ[i] = _logsumexp(terms)
    end
    return logρ
end

# --- Base Geometry: FisherRao (weighted particles + ESS resampling) ---
#
# Fisher-Rao gradient flow of KL(ρ ‖ π): ∂ₜρ = -ρ (f - E_ρ f) with f = log(ρ/π).
# On weighted particles the update is d log wᵢ = Δt (log π(xᵢ) - log ρ̂(xᵢ)).
# The normalisation removes the E_ρ f term. ρ̂ is a weighted Gaussian KDE. With log π alone
# the flow minimises the potential energy and puts all weight on the mode of π.
function step_geometry!(
    rng, state::ParticleState, ::FisherRao, ℓ, int::ForwardEuler, sampler
)
    dt = int.dt
    N = size(state.particles, 2)
    if N > 1
        w = exp.(state.logweights)
        logρ̂ = _log_kde(state.particles, w)
        for i in 1:N
            x = @view state.particles[:, i]
            state.logweights[i] += dt * (LogDensityProblems.logdensity(ℓ, x) - logρ̂[i])
        end
    end
    _normalize_logweights!(state.logweights)

    if sampler.representation isa WeightedParticles
        if _ess(state.logweights) < sampler.representation.ess_threshold * N
            _systematic_resample!(rng, state)
        end
    end
    return state
end
