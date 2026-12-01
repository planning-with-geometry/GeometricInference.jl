struct GradientFlow{F<:AbstractFunctional,G<:AbstractGeometry}
    functional::F
    geometry::G
end

# Default functional is KL()
GradientFlow(g::AbstractGeometry) = GradientFlow(KL(), g)

# Pretty printing
Base.show(io::IO, ::KL) = print(io, "KL")
Base.show(io::IO, ::Wasserstein) = print(io, "Wasserstein")
Base.show(io::IO, ::FisherRao) = print(io, "FisherRao")
Base.show(io::IO, g::Stein) = print(io, "Stein(", g.kernel, ")")
Base.show(io::IO, ::Newton) = print(io, "Newton")
Base.show(io::IO, ::CovPreconditioner) = print(io, "Cov")
function Base.show(io::IO, p::MatrixPreconditioner)
    return print(io, "MatrixPreconditioner(", size(p.matrix), ")")
end
Base.show(io::IO, ::FullRankGaussian) = print(io, "FullRankGaussian")
Base.show(io::IO, ::MeanFieldGaussian) = print(io, "MeanFieldGaussian")
function Base.show(io::IO, q::GaussianMixture)
    return print(io, "GaussianMixture(", q.n_components, ", ", q.component_family, ")")
end
Base.show(io::IO, g::ScaledGeometry) = print(io, g.weight, " * ", g.geometry)
function Base.show(io::IO, g::PreconditionedGeometry)
    return print(io, g.preconditioner, " * ", g.geometry)
end
Base.show(io::IO, g::SumGeometry) = join(io, g.geometries, " ⊕ ")
Base.show(io::IO, g::ProjectedGeometry) = print(io, "(", g.geometry, ") ↓ ", g.family)
function Base.show(io::IO, f::GradientFlow)
    return print(io, "GradientFlow(", f.functional, ", ", f.geometry, ")")
end
