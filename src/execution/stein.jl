"""
    MedianRBF()

Gaussian RBF kernel with bandwidth chosen per step via the median heuristic:
h² = median(‖xᵢ - xⱼ‖²) / (2 log(N + 1)).
"""
struct MedianRBF <: KernelFunctions.Kernel end

function _rbf_h2(::MedianRBF, X::AbstractMatrix)
    N = size(X, 2)
    N <= 1 && return 1.0
    dists_sq = Float64[]
    sizehint!(dists_sq, (N * (N - 1)) ÷ 2)
    @inbounds for j in 1:(N - 1), i in (j + 1):N
        d2 = zero(Float64)
        for r in axes(X, 1)
            diff = X[r, i] - X[r, j]
            d2 += diff * diff
        end
        push!(dists_sq, d2)
    end
    return max(median(dists_sq) / (2 * log(N + 1)), 1e-6)
end

# KernelFunctions.RBFKernel() == SqExponentialKernel() has unit lengthscale (h² = 1.0)
_rbf_h2(::SqExponentialKernel, ::AbstractMatrix) = 1.0

function step_geometry!(rng, state::ParticleState, g::Stein, ℓ, int::ForwardEuler, sampler)
    X = state.particles
    d, N = size(X)
    w = isnothing(state.logweights) ? fill(1.0 / N, N) : exp.(state.logweights)
    h2 = _rbf_h2(g.kernel, X)

    # Precompute scores ∇ log π(xⱼ)
    grads = Matrix{eltype(X)}(undef, d, N)
    for j in 1:N
        grad = _grad_logdensity(ℓ, Vector(view(X, :, j)), sampler.ad)
        grads[:, j] .= grad
    end

    # SVGD velocity field ϕ*(xᵢ)
    vel = zeros(eltype(X), d, N)
    for i in 1:N
        xi = view(X, :, i)
        vi = view(vel, :, i)
        for j in 1:N
            xj = view(X, :, j)
            diff = xj .- xi
            d2 = dot(diff, diff)
            kval = exp(-d2 / (2 * h2))
            wj = w[j]
            @. vi += wj * (kval * @view(grads[:, j]) - (kval / h2) * diff)
        end
    end

    @. X += int.dt * vel
    return state
end
