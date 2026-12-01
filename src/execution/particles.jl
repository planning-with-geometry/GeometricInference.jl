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

# --- Base Geometry: FisherRao (weighted particles + ESS resampling) ---
function step_geometry!(
    rng, state::ParticleState, ::FisherRao, ℓ, int::ForwardEuler, sampler
)
    dt = int.dt
    N = size(state.particles, 2)
    for i in 1:N
        x = @view state.particles[:, i]
        state.logweights[i] += dt * LogDensityProblems.logdensity(ℓ, x)
    end
    _normalize_logweights!(state.logweights)

    if sampler.representation isa WeightedParticles
        if _ess(state.logweights) < sampler.representation.ess_threshold * N
            _systematic_resample!(rng, state)
        end
    end
    return state
end
