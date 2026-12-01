module GeometricInference

using KernelFunctions

export AbstractFunctional, KL
export AbstractGeometry, Wasserstein, FisherRao, Stein
export AbstractPreconditioner, Newton, CovPreconditioner, MatrixPreconditioner
export AbstractVariationalFamily, FullRankGaussian, MeanFieldGaussian, GaussianMixture
export ScaledGeometry, PreconditionedGeometry, SumGeometry, ProjectedGeometry
export GradientFlow, Project
export ⊕, ↓

include("grammar/functionals.jl")
include("grammar/geometries.jl")
include("grammar/preconditioners.jl")
include("grammar/projections.jl")
include("grammar/algebra.jl")
include("grammar/flows.jl")

end
