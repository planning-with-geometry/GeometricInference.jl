module GeometricInferenceTuringExt

using GeometricInference
using GeometricInference:
    GeometricSampler,
    GeometricTransition,
    ParticleState,
    WeightedParticles,
    _systematic_resample!

using Turing
using Turing: DynamicPPL
using AbstractMCMC
using Random

# Holds the linked LogDensityFunction alongside the underlying ParticleState
struct TuringParticleState{L,S<:ParticleState}
    ldf::L
    state::S
end

# ---------------------------------------------------------------------------
# Direct Turing 0.49+ integration: sample(model, GeometricSampler(...), n_steps)
# ---------------------------------------------------------------------------

function AbstractMCMC.step(
    rng::AbstractRNG,
    model::DynamicPPL.Model,
    sampler::GeometricSampler;
    initial_params=DynamicPPL.InitFromPrior(),
    kwargs...,
)
    # Link model to unconstrained R^d using DynamicPPL's modern LinkAll() strategy
    ldf = DynamicPPL.LogDensityFunction(
        model, DynamicPPL.getlogjoint_internal, DynamicPPL.LinkAll(); adtype=sampler.ad
    )
    ldm = AbstractMCMC.LogDensityModel(ldf)

    # Convert DynamicPPL init strategy to an unconstrained parameter vector (or nothing)
    init_vec = if isnothing(initial_params) || initial_params isa DynamicPPL.InitFromPrior
        nothing
    elseif initial_params isa DynamicPPL.AbstractInitStrategy
        _, init_vi = DynamicPPL.init!!(
            rng, model, DynamicPPL.VarInfo(), initial_params, DynamicPPL.LinkAll()
        )
        init_vi[:]
    else
        initial_params
    end

    transition, state = AbstractMCMC.step(
        rng, ldm, sampler; initial_params=init_vec, kwargs...
    )
    return transition, TuringParticleState(ldf, state)
end

function AbstractMCMC.step(
    rng::AbstractRNG,
    model::DynamicPPL.Model,
    sampler::GeometricSampler,
    tstate::TuringParticleState;
    kwargs...,
)
    ldm = AbstractMCMC.LogDensityModel(tstate.ldf)
    transition, state = AbstractMCMC.step(rng, ldm, sampler, tstate.state; kwargs...)
    return transition, TuringParticleState(tstate.ldf, state)
end

function _bundle_geometric_samples(
    ts::Vector{<:GeometricTransition},
    model::DynamicPPL.Model,
    sampler::GeometricSampler,
    tstate::TuringParticleState,
    chain_type::Type;
    resample::Bool=true,
    kwargs...,
)
    rng = Random.default_rng()
    final_t = last(ts)
    particles = copy(final_t.particles)
    logweights = copy(final_t.logweights)

    # For weighted flows (e.g. WFR), optionally resample so chain summaries are unbiased
    if resample && sampler.representation isa WeightedParticles
        tmp_state = ParticleState(particles, logweights, length(ts))
        _systematic_resample!(rng, tmp_state)
        particles = tmp_state.particles
        logweights = tmp_state.logweights
    end

    N = size(particles, 2)
    pws = Vector{DynamicPPL.ParamsWithStats}(undef, N)

    # Transform each particle back from unconstrained R^d to constrained model space
    for j in 1:N
        init_strategy = DynamicPPL.InitFromVector(
            Vector(@view(particles[:, j])), tstate.ldf
        )
        pws[j] = DynamicPPL.ParamsWithStats(
            init_strategy, model, (logweight=logweights[j], ess=final_t.ess)
        )
    end

    # Delegates to Turing/DynamicPPL's chain bundling (supports VNChain, MCMCChains.Chains, etc.)
    return AbstractMCMC.bundle_samples(
        pws, model, sampler, tstate, chain_type; kwargs...
    )
end

# Disambiguate against FlexiChainsDynamicPPLExt's Type{VNChain} method
function AbstractMCMC.bundle_samples(
    ts::Vector{<:GeometricTransition},
    model::DynamicPPL.Model,
    sampler::GeometricSampler,
    tstate::TuringParticleState,
    chain_type::Type{Turing.VNChain};
    kwargs...,
)
    return _bundle_geometric_samples(ts, model, sampler, tstate, chain_type; kwargs...)
end

function AbstractMCMC.bundle_samples(
    ts::Vector{<:GeometricTransition},
    model::DynamicPPL.Model,
    sampler::GeometricSampler,
    tstate::TuringParticleState,
    chain_type::Type;
    kwargs...,
)
    return _bundle_geometric_samples(ts, model, sampler, tstate, chain_type; kwargs...)
end

end # module GeometricInferenceTuringExt
