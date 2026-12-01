struct ScaledGeometry{T<:Real,G<:AbstractGeometry} <: AbstractGeometry
    weight::T
    geometry::G
    function ScaledGeometry(w::T, g::G) where {T<:Real,G<:AbstractGeometry}
        w > 0 || throw(ArgumentError("Geometry weight must be positive, got $w"))
        return new{T,G}(w, g)
    end
end

struct PreconditionedGeometry{P<:AbstractPreconditioner,G<:AbstractGeometry} <:
       AbstractGeometry
    preconditioner::P
    geometry::G
end

struct SumGeometry{T<:Tuple{Vararg{AbstractGeometry}}} <: AbstractGeometry
    geometries::T
end

struct ProjectedGeometry{G<:AbstractGeometry,Q<:AbstractVariationalFamily} <:
       AbstractGeometry
    geometry::G
    family::Q
end

# Scaling: α * G
Base.:*(α::Real, g::AbstractGeometry) = ScaledGeometry(α, g)

# Preconditioning: M * G
Base.:*(p::AbstractPreconditioner, g::AbstractGeometry) = PreconditionedGeometry(p, g)
function Base.:*(M::AbstractMatrix, g::AbstractGeometry)
    return PreconditionedGeometry(MatrixPreconditioner(M), g)
end

# Direct sum / infimal convolution: G₁ ⊕ G₂  (type `\oplus` + Tab)
⊕(g1::AbstractGeometry, g2::AbstractGeometry) = SumGeometry((g1, g2))
⊕(g1::SumGeometry, g2::AbstractGeometry) = SumGeometry((g1.geometries..., g2))
⊕(g1::AbstractGeometry, g2::SumGeometry) = SumGeometry((g1, g2.geometries...))
⊕(g1::SumGeometry, g2::SumGeometry) = SumGeometry((g1.geometries..., g2.geometries...))

# Projection onto a variational family: G ↓ Q  (type `\downarrow` + Tab)
↓(g::AbstractGeometry, q::AbstractVariationalFamily) = ProjectedGeometry(g, q)
Project(g::AbstractGeometry, q::AbstractVariationalFamily) = g↓q
