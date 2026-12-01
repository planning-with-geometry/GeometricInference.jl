module GeometricInference

using KernelFunctions
using LinearAlgebra
using AbstractMCMC
using LogDensityProblems
using DifferentiationInterface
using Random
using Statistics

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

include("execution/types.jl")
include("execution/traits.jl")
include("execution/particles.jl")
include("execution/mcmc.jl")
include("execution/newton.jl")
include("execution/projection.jl")
include("execution/constraints.jl")
include("execution/stein.jl")

export AbstractRepresentation, ParticleCloud, WeightedParticles,
       AbstractIntegrator, ForwardEuler, LieTrotter, Strang,
       GeometricSampler, ParticleState, GeometricTransition

export MedianRBF

# Domain Constraints
export AbstractConstraint,
       BoxConstraint,
       SimplexConstraint,
       BallConstraint,
       CustomConstraint,
       Constrain,
       Constrained,
       project!

end
