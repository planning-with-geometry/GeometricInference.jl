# Compute (∇ log π(x), -∇² log π(x)) using LogDensityProblems (order 2) or DifferentiationInterface
function _grad_and_neg_hessian(ℓ, x::AbstractVector{T}, ad) where {T}
    xv = Vector{T}(x)
    cap = _capability_order(LogDensityProblems.capabilities(ℓ))

    if cap >= 2
        _, grad, hess = LogDensityProblems.logdensity_gradient_and_hessian(ℓ, xv)
        return grad, -hess
    elseif !isnothing(ad)
        f(z) = LogDensityProblems.logdensity(ℓ, z)
        grad = cap >= 1 ?
            LogDensityProblems.logdensity_and_gradient(ℓ, xv)[2] :
            DifferentiationInterface.gradient(f, ad, xv)
        hess = DifferentiationInterface.hessian(f, ad, xv)
        return grad, -hess
    else
        throw(ArgumentError(
            "Newton flow requires 2nd-order derivatives, but target only supports order $cap and `ad === nothing`."
        ))
    end
end

# Regularize symmetric matrix H to SPD and return (H⁻¹, H⁻¹/²)
function _spd_inv_and_invsqrt(H::AbstractMatrix{T}; min_eig::Real=1e-4) where {T}
    F = eigen(Symmetric(H))
    λ = max.(F.values, T(min_eig))
    V = F.vectors
    H_inv = V * Diagonal(inv.(λ)) * V'
    H_invsqrt = V * Diagonal(inv.(sqrt.(λ))) * V'
    return H_inv, H_invsqrt
end

# KDE score estimator ξ_k(x_n) ≈ ∇ log ρ_k(x_n) using RBF kernel with median-heuristic bandwidth
function _kde_score(X::AbstractMatrix{T}, w::AbstractVector) where {T}
    d, N = size(X)
    # Median pairwise squared distance heuristic
    dists2 = T[]
    sizehint!(dists2, (N * (N - 1)) ÷ 2)
    for i in 1:N-1, j in i+1:N
        diff = view(X, :, i) .- view(X, :, j)
        push!(dists2, dot(diff, diff))
    end
    med = isempty(dists2) ? one(T) : median(dists2)
    h2 = max(med / max(log(T(N) + one(T)), one(T)), T(1e-6))

    scores = Matrix{T}(undef, d, N)
    for n in 1:N
        xn = view(X, :, n)
        num = zeros(T, d)
        den = zero(T)
        for m in 1:N
            xm = view(X, :, m)
            diff = xn .- xm
            kval = w[m] * exp(-dot(diff, diff) / (2 * h2))
            den += kval
            @. num += -(kval / h2) * diff
        end
        scores[:, n] .= num ./ max(den, T(1e-12))
    end
    return scores
end

# --- Newton * Wasserstein (Algorithm 2: Wasserstein Newton's method with affine models) ---
# Wang & Li (2020), "Information Newton's flow: second-order optimization method in probability space"
#
#   v_k^n = ∇f(x_k^n) + ξ_k(x_k^n),   where f = -log π and ξ_k ≈ ∇log ρ_k
#   H_k [s_k; b_k] = -u_k
#   x_{k+1}^n = x_k^n + dt * (diag(s_k) x_k^n + b_k)
function step_geometry!(
    rng,
    state::ParticleState,
    g::PreconditionedGeometry{Newton,Wasserstein},
    ℓ,
    int::ForwardEuler,
    sampler,
)
    X = state.particles
    T = eltype(X)
    d, N = size(X)
    w = isnothing(state.logweights) ? fill(one(T) / N, N) : exp.(state.logweights)
    ϵ = T(1e-4)

    # Estimate ∇log ρ_k(x_k^n)
    ξ = _kde_score(X, w)

    # Assemble 2d × 2d Wasserstein Hessian H_k and 2d gradient u_k
    H11 = Matrix{T}(I, d, d)
    H12 = zeros(T, d, d)
    H22 = zeros(T, d, d)
    u1 = zeros(T, d)
    u2 = zeros(T, d)

    for n in 1:N
        xn = view(X, :, n)
        wn = w[n]
        grad_logπ, hess_f = _grad_and_neg_hessian(ℓ, xn, sampler.ad)  # hess_f = ∇²f = -∇²log π

        # v_k^n = ∇f(x_k^n) + ξ_k(x_k^n) = -∇log π(x_k^n) + ξ_k(x_k^n)
        vn = view(ξ, :, n) .- grad_logπ
        @. u1 += wn * xn * vn
        @. u2 += wn * vn

        # H_reg = ∇²f(x_k^n) + ϵ I
        H_reg = hess_f + ϵ * I
        Dx = Diagonal(xn)
        H11 .+= wn .* (Dx * H_reg * Dx)
        H12 .+= wn .* (Dx * H_reg)
        H22 .+= wn .* H_reg
    end

    H_k = [H11 H12; H12' H22]
    u_k = vcat(u1, u2)

    H_inv, _ = _spd_inv_and_invsqrt(H_k; min_eig=ϵ)
    sb = -(H_inv * u_k)
    s_k = view(sb, 1:d)
    b_k = view(sb, (d + 1):(2d))

    # Deterministic Wasserstein Newton transport
    dt = T(int.dt)
    for n in 1:N
        xn = view(X, :, n)
        @. xn += dt * (s_k * xn + b_k)
    end
    return state
end

# --- Newton * Stein (Stein Variational Newton / block-diagonal SVN) ---
function step_geometry!(
    rng,
    state::ParticleState,
    g::PreconditionedGeometry{Newton,<:Stein},
    ℓ,
    int::ForwardEuler,
    sampler,
)
    X = state.particles
    d, N = size(X)
    w = isnothing(state.logweights) ? fill(1.0 / N, N) : exp.(state.logweights)
    h2 = _rbf_h2(g.geometry.kernel, X)

    # Precompute scores and negative Hessians at all particles
    grads = Matrix{eltype(X)}(undef, d, N)
    neg_hessians = Vector{Matrix{eltype(X)}}(undef, N)
    for j in 1:N
        grad, H_neg = _grad_and_neg_hessian(ℓ, view(X, :, j), sampler.ad)
        grads[:, j] .= grad
        neg_hessians[j] = H_neg
    end

    # Compute block-diagonal SVN update for each particle
    delta = zeros(eltype(X), d, N)
    for i in 1:N
        xi = view(X, :, i)
        phi = zeros(eltype(X), d)
        H_svn = zeros(eltype(X), d, d)

        for j in 1:N
            xj = view(X, :, j)
            diff = xj .- xi
            d2 = dot(diff, diff)
            kval = exp(-d2 / (2 * h2))
            kgrad = -(kval / h2) .* diff      # ∇_{xⱼ} k(xⱼ, xᵢ)
            wj = w[j]

            @. phi += wj * (kval * @view(grads[:, j]) + kgrad)
            H_svn .+= wj .* (kval^2 .* neg_hessians[j] .+ kgrad * kgrad')
        end

        H_inv, _ = _spd_inv_and_invsqrt(H_svn)
        delta[:, i] .= H_inv * phi
    end

    @. X += int.dt * delta
    return state
end
