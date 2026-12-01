function AbstractMCMC.step(
    rng::AbstractRNG,
    model::AbstractMCMC.LogDensityModel,
    sampler::GeometricSampler;
    initial_params=nothing,
    kwargs...,
)
    ℓ = model.logdensity
    check_capabilities(ℓ, sampler.flow, sampler.ad)
    state = init_state(rng, ℓ, sampler.representation; initial_params=initial_params)
    return AbstractMCMC.step(rng, model, sampler, state; kwargs...)
end

function AbstractMCMC.step(
    rng::AbstractRNG,
    model::AbstractMCMC.LogDensityModel,
    sampler::GeometricSampler,
    state::ParticleState;
    kwargs...,
)
    ℓ = model.logdensity
    step_flow!(rng, state, sampler.flow, ℓ, sampler)
    state.step += 1
    transition = GeometricTransition(
        copy(state.particles), copy(state.logweights), _ess(state.logweights)
    )
    return transition, state
end

# ---------------------------------------------------------------------------
# Single-particle AbstractMCMC parameter interface (for externalsampler / Gibbs)
# ---------------------------------------------------------------------------

function AbstractMCMC.getparams(state::ParticleState)
    size(state.particles, 2) == 1 || throw(
        ArgumentError(
            "AbstractMCMC.getparams is only supported for single-particle states " *
            "(got $(size(state.particles, 2)) particles).",
        ),
    )
    return vec(copy(state.particles))
end

function AbstractMCMC.setparams!!(
    ::AbstractMCMC.LogDensityModel, state::ParticleState, params::AbstractVector
)
    size(state.particles, 2) == 1 || throw(
        ArgumentError(
            "AbstractMCMC.setparams!! is only supported for single-particle states " *
            "(got $(size(state.particles, 2)) particles).",
        ),
    )
    state.particles[:, 1] .= params
    return state
end

AbstractMCMC.getstats(state::ParticleState) = (ess=_ess(state.logweights),)
