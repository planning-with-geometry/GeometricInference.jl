abstract type AbstractRepresentation end

struct ParticleCloud <: AbstractRepresentation
    n_particles::Int
    function ParticleCloud(n::Int)
        n > 0 || throw(ArgumentError("n_particles must be positive"))
        return new(n)
    end
end

struct WeightedParticles <: AbstractRepresentation
    n_particles::Int
    ess_threshold::Float64
    function WeightedParticles(n::Int; ess_threshold::Real=0.5)
        n > 0 || throw(ArgumentError("n_particles must be positive"))
        0.0 <= ess_threshold <= 1.0 ||
            throw(ArgumentError("ess_threshold must be in [0, 1]"))
        return new(n, Float64(ess_threshold))
    end
end

abstract type AbstractIntegrator end

struct ForwardEuler <: AbstractIntegrator
    dt::Float64
end

struct LieTrotter <: AbstractIntegrator
    dt::Float64
end

struct Strang <: AbstractIntegrator
    dt::Float64
end

"""
    GeometricSampler(flow; dt=0.01, n_particles=50, ess_threshold=0.5,
                     representation=nothing, integrator=nothing, ad=nothing)

Concrete `AbstractMCMC.AbstractSampler` executing a symbolic `GradientFlow`.
"""
struct GeometricSampler{
    F<:GradientFlow,R<:AbstractRepresentation,I<:AbstractIntegrator,AD
} <: AbstractMCMC.AbstractSampler
    flow::F
    representation::R
    integrator::I
    ad::AD
end

function GeometricSampler(
    flow::GradientFlow;
    dt::Real=0.01,
    n_particles::Int=50,
    ess_threshold::Real=0.5,
    representation::Union{Nothing,AbstractRepresentation}=nothing,
    integrator::Union{Nothing,AbstractIntegrator}=nothing,
    ad=nothing,
)
    rep = something(
        representation, default_representation(flow; n_particles, ess_threshold)
    )
    int = something(integrator, default_integrator(flow; dt=Float64(dt)))
    return GeometricSampler(flow, rep, int, ad)
end

mutable struct ParticleState{T<:AbstractFloat}
    particles::Matrix{T}       # d × N
    logweights::Vector{T}      # length N (normalized so logsumexp(logweights) ≈ 0)
    step::Int
end

struct GeometricTransition{T<:AbstractFloat}
    particles::Matrix{T}
    logweights::Vector{T}
    ess::T
end
