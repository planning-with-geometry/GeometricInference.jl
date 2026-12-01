# Bures–Wasserstein variational projection on ParticleState:
#   (v_ρ, r_ρ) = (-Π_ρ g_ρ, 0)
# where Π_ρ projects the Wasserstein gradient g_ρ = ∇log(ρ/π) onto the
# tangent space of affine velocity fields v(x) = b + S(x - μ).
#
# Pushing particles by x ← μ̂ + Δμ + A * (x - μ̂) with A = exp(dt * S)
# is a first-order Bures–Wasserstein integrator that guarantees Σ̂' = A Σ̂ A' ≻ 0:
#   μ̂' = μ̂ + Δμ
#   Σ̂' = A * Σ̂ * A'

function _particle_weights(state::ParticleState)
    T = eltype(state.particles)
    N = size(state.particles, 2)
    if isnothing(state.logweights)
        return fill(one(T) / N, N)
    end
    lw = state.logweights
    m = maximum(lw)
    if !isfinite(m)
        return fill(one(T) / N, N)
    end
    w = @. T(exp(lw - m))
    s = sum(w)
    return (isfinite(s) && s > zero(T)) ? (w ./ s) : fill(one(T) / N, N)
end

function _weighted_mean_and_centered(X::AbstractMatrix{T}, w::AbstractVector) where {T}
    μ = X * w
    Xc = X .- μ
    return μ, Xc
end

# Compute target scores ∇log π(x_j) for all particles
function _particle_scores(ℓ, X::AbstractMatrix{T}, ad) where {T}
    d, N = size(X)
    S = Matrix{T}(undef, d, N)
    cap = _capability_order(LogDensityProblems.capabilities(ℓ))
    f(z) = LogDensityProblems.logdensity(ℓ, z)
    for j in 1:N
        xj = Vector{T}(view(X, :, j))
        grad = cap >= 1 ?
            LogDensityProblems.logdensity_and_gradient(ℓ, xj)[2] :
            DifferentiationInterface.gradient(f, ad, xj)
        S[:, j] .= grad
    end
    return S
end

# Mask weights to particles with finite scores and renormalize
function _finite_score_weights(scores::AbstractMatrix{T}, w::AbstractVector{T}) where {T}
    N = size(scores, 2)
    wf = Vector{T}(undef, N)
    s = zero(T)
    for j in 1:N
        ok = all(isfinite, view(scores, :, j))
        wj = ok ? w[j] : zero(T)
        wf[j] = wj
        s += wj
    end
    if s > zero(T)
        wf ./= s
    end
    return wf, s > zero(T)
end

# --- Wasserstein() ↓ FullRankGaussian() ---
function step_geometry!(
    rng,
    state::ParticleState,
    g::ProjectedGeometry{Wasserstein,FullRankGaussian},
    ℓ,
    int::ForwardEuler,
    sampler,
)
    X = state.particles
    T = eltype(X)
    w = _particle_weights(state)

    μ, Xc = _weighted_mean_and_centered(X, w)
    scores = _particle_scores(ℓ, X, sampler.ad)

    wf, has_finite = _finite_score_weights(scores, w)
    has_finite || return state

    # Empirical covariance Σ̂ = ∑ w_j (x_j - μ)(x_j - μ)'
    Xc_w = Xc .* w'
    Σ = Symmetric(Xc_w * Xc')

    # Mean score b and cross-covariance C over finite-score particles
    scores_clean = ifelse.(isfinite.(scores), scores, zero(T))
    b = scores_clean * wf
    C = (Xc .* wf') * scores_clean'

    Σ_inv, _ = _spd_inv_and_invsqrt(Matrix(Σ); min_eig=T(1e-6))

    # L²(ρ)-projected symmetric velocity matrix via Stein's identity:
    #   S = Σ⁻¹ + ½(Σ⁻¹ C + C' Σ⁻¹)
    M = Σ_inv * C
    S_mat = Symmetric(Σ_inv .+ T(0.5) .* (M .+ M'))

    dt = T(int.dt)
    max_log_scale = T(0.5) # per-step principal-axis scale in [e^-0.5, e^0.5]
    F = eigen(S_mat)
    scales = @. exp(clamp(dt * F.values, -max_log_scale, max_log_scale))
    A = F.vectors * Diagonal(scales) * F.vectors'

    # Trust-region cap on mean displacement in Mahalanobis norm
    Δμ = dt .* b
    mahal_sq = dot(Δμ, Σ_inv * Δμ)
    max_mahal = T(2.0)
    if isfinite(mahal_sq) && mahal_sq > max_mahal^2
        Δμ .*= max_mahal / sqrt(mahal_sq)
    elseif !isfinite(mahal_sq)
        fill!(Δμ, zero(T))
    end

    # Deterministic Bures–Wasserstein transport: x_j ← μ + Δμ + A * (x_j - μ)
    X .= μ .+ Δμ .+ A * Xc
    return state
end

# --- Wasserstein() ↓ MeanFieldGaussian() ---
function step_geometry!(
    rng,
    state::ParticleState,
    g::ProjectedGeometry{Wasserstein,MeanFieldGaussian},
    ℓ,
    int::ForwardEuler,
    sampler,
)
    X = state.particles
    T = eltype(X)
    w = _particle_weights(state)

    μ, Xc = _weighted_mean_and_centered(X, w)
    scores = _particle_scores(ℓ, X, sampler.ad)

    wf, has_finite = _finite_score_weights(scores, w)
    has_finite || return state

    scores_clean = ifelse.(isfinite.(scores), scores, zero(T))
    σ2 = vec(sum((Xc .^ 2) .* w'; dims=2))
    b = scores_clean * wf
    c = vec(sum((Xc .* scores_clean) .* wf'; dims=2))

    # Diagonal S_ii = (1 + c_i) / max(σ²_i, ε)
    σ2_safe = max.(σ2, T(1e-6))
    s_diag = @. (one(T) + c) / σ2_safe

    dt = T(int.dt)
    max_log_scale = T(0.5)
    scale = @. exp(clamp(dt * s_diag, -max_log_scale, max_log_scale))

    Δμ = dt .* b
    mahal_sq = sum(@. Δμ^2 / σ2_safe)
    max_mahal = T(2.0)
    if isfinite(mahal_sq) && mahal_sq > max_mahal^2
        Δμ .*= max_mahal / sqrt(mahal_sq)
    elseif !isfinite(mahal_sq)
        fill!(Δμ, zero(T))
    end

    X .= μ .+ Δμ .+ scale .* Xc
    return state
end
