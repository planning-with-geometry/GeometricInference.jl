abstract type AbstractPreconditioner end

"""
    Newton()

Second-order (Hessian / Gauss-Newton) preconditioner.
"""
struct Newton <: AbstractPreconditioner end

"""
    CovPreconditioner()

Empirical covariance preconditioner (affine-invariant / Kalman–Wasserstein).
"""
struct CovPreconditioner <: AbstractPreconditioner end

"""
    MatrixPreconditioner(M)

Constant positive-definite matrix preconditioner.
"""
struct MatrixPreconditioner{T<:AbstractMatrix} <: AbstractPreconditioner
    matrix::T
end
