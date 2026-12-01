abstract type AbstractConstraint end

struct BoxConstraint{L,U} <: AbstractConstraint
    lower::L
    upper::U
end

struct SimplexConstraint <: AbstractConstraint end

struct BallConstraint{C,R<:Real} <: AbstractConstraint
    center::C
    radius::R
end
BallConstraint(radius::Real) = BallConstraint(nothing, float(radius))

struct CustomConstraint{F} <: AbstractConstraint
    project!::F
end

function project!(x::AbstractVector, c::BoxConstraint)
    @. x = clamp(x, c.lower, c.upper)
    return x
end

# Duchi et al. (2008) O(d log d) Euclidean projection onto {x ≥ 0, ∑xᵢ = 1}
function project!(x::AbstractVector, ::SimplexConstraint)
    u = sort(x; rev=true)
    cssv = cumsum(u) .- 1
    ρ = 0
    for j in eachindex(u)
        if u[j] - cssv[j] / j > 0
            ρ = j
        end
    end
    θ = cssv[ρ] / ρ
    @. x = max(x - θ, zero(eltype(x)))
    return x
end

function project!(x::AbstractVector, c::BallConstraint)
    if c.center === nothing
        nrm = norm(x)
        if nrm > c.radius
            x .*= (c.radius / nrm)
        end
    else
        diff = x .- c.center
        nrm = norm(diff)
        if nrm > c.radius
            @. x = c.center + (c.radius / nrm) * diff
        end
    end
    return x
end

project!(x::AbstractVector, c::CustomConstraint) = (c.project!(x); x)

function project_particles!(state::ParticleState, constraint::AbstractConstraint)
    X = state.particles
    for i in axes(X, 2)
        project!(view(X, :, i), constraint)
    end
    return state
end

struct Constrain{C<:AbstractConstraint} <: AbstractGeometry
    constraint::C
end

struct Constrained{G<:AbstractGeometry,C<:AbstractConstraint} <: AbstractGeometry
    geometry::G
    constraint::C
end

function step_geometry!(rng, state::ParticleState, g::Constrain, ℓ, int::ForwardEuler, sampler)
    return project_particles!(state, g.constraint)
end

function step_geometry!(rng, state::ParticleState, g::Constrained, ℓ, int::ForwardEuler, sampler)
    step_geometry!(rng, state, g.geometry, ℓ, int, sampler)
    return project_particles!(state, g.constraint)
end

required_order(::Constrain) = 0
required_order(g::Constrained) = required_order(g.geometry)
