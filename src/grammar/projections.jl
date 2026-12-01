abstract type AbstractVariationalFamily end

struct FullRankGaussian <: AbstractVariationalFamily end
struct MeanFieldGaussian <: AbstractVariationalFamily end

struct GaussianMixture{F<:AbstractVariationalFamily} <: AbstractVariationalFamily
    n_components::Int
    component_family::F
    function GaussianMixture(
        n_components::Int, family::F=FullRankGaussian()
    ) where {F<:AbstractVariationalFamily}
        n_components ≥ 1 || throw(ArgumentError("n_components must be ≥ 1"))
        return new{F}(n_components, family)
    end
end
