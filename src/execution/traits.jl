# Derivative order required by a geometry AST (0 = logdensity, 1 = gradient, 2 = Hessian)
required_order(::FisherRao) = 0
required_order(::Wasserstein) = 1
required_order(::Stein) = 1
required_order(g::ScaledGeometry) = required_order(g.geometry)
required_order(g::SumGeometry) = maximum(required_order, g.geometries)
required_order(g::ProjectedGeometry) = required_order(g.geometry)
function required_order(g::PreconditionedGeometry)
    return max(required_order(g.preconditioner), required_order(g.geometry))
end

required_order(::MatrixPreconditioner) = 0
required_order(::CovPreconditioner) = 0
required_order(::Newton) = 2

# Detect whether FisherRao appears anywhere in the AST
has_fisher_rao(::FisherRao) = true
has_fisher_rao(::AbstractGeometry) = false
has_fisher_rao(g::ScaledGeometry) = has_fisher_rao(g.geometry)
has_fisher_rao(g::PreconditionedGeometry) = has_fisher_rao(g.geometry)
has_fisher_rao(g::ProjectedGeometry) = has_fisher_rao(g.geometry)
has_fisher_rao(g::SumGeometry) = any(has_fisher_rao, g.geometries)

function default_representation(flow::GradientFlow; n_particles::Int, ess_threshold::Real)
    return if has_fisher_rao(flow.geometry)
        WeightedParticles(n_particles; ess_threshold)
    else
        ParticleCloud(n_particles)
    end
end

function default_integrator(flow::GradientFlow; dt::Float64)
    return flow.geometry isa SumGeometry ? Strang(dt) : ForwardEuler(dt)
end

_capability_order(::LogDensityProblems.LogDensityOrder{K}) where {K} = K
_capability_order(::Nothing) = -1

function check_capabilities(ℓ, flow::GradientFlow, ad)
    req = required_order(flow.geometry)
    cap = _capability_order(LogDensityProblems.capabilities(ℓ))
    if cap < req && isnothing(ad)
        throw(
            ArgumentError(
                "Flow $(flow) requires derivative order $req, but target only supports order $cap. " *
                "Provide a DifferentiationInterface backend via `ad=...` or wrap the target with gradients.",
            ),
        )
    end
    return nothing
end

function _grad_logdensity(ℓ, x::AbstractVector, ad)
    if _capability_order(LogDensityProblems.capabilities(ℓ)) >= 1
        _, grad = LogDensityProblems.logdensity_and_gradient(ℓ, x)
        return grad
    elseif !isnothing(ad)
        return DifferentiationInterface.gradient(
            z -> LogDensityProblems.logdensity(ℓ, z), ad, Vector(x)
        )
    else
        throw(
            ArgumentError(
                "Target does not provide gradients and no DifferentiationInterface backend `ad` was given.",
            ),
        )
    end
end
