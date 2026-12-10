using Test
using Random
using Statistics
using LinearAlgebra
using AbstractMCMC
using LogDensityProblems
using KernelFunctions
using GeometricInference

# Simple Gaussian target: N(μ, I)
struct GaussianTarget
    μ::Vector{Float64}
end

LogDensityProblems.dimension(t::GaussianTarget) = length(t.μ)
function LogDensityProblems.capabilities(::Type{GaussianTarget})
    return LogDensityProblems.LogDensityOrder{1}()
end
LogDensityProblems.logdensity(t::GaussianTarget, x) = -0.5 * sum(abs2, x .- t.μ)
function LogDensityProblems.logdensity_and_gradient(t::GaussianTarget, x)
    return (LogDensityProblems.logdensity(t, x), -(x .- t.μ))
end

# 0th-order target for testing capability checks
struct ZeroOrderTarget
    d::Int
end
LogDensityProblems.dimension(t::ZeroOrderTarget) = t.d
function LogDensityProblems.capabilities(::Type{ZeroOrderTarget})
    return LogDensityProblems.LogDensityOrder{0}()
end
LogDensityProblems.logdensity(::ZeroOrderTarget, x) = -0.5 * sum(abs2, x)

# 2nd-order anisotropic Gaussian target: N(μ, diag(σ²))
struct AnisotropicGaussianTarget
    μ::Vector{Float64}
    inv_var::Vector{Float64}
end

LogDensityProblems.dimension(t::AnisotropicGaussianTarget) = length(t.μ)
function LogDensityProblems.capabilities(::Type{AnisotropicGaussianTarget})
    return LogDensityProblems.LogDensityOrder{2}()
end
function LogDensityProblems.logdensity(t::AnisotropicGaussianTarget, x)
    return -0.5 * sum(t.inv_var .* abs2.(x .- t.μ))
end
function LogDensityProblems.logdensity_and_gradient(t::AnisotropicGaussianTarget, x)
    return (LogDensityProblems.logdensity(t, x), -t.inv_var .* (x .- t.μ))
end
function LogDensityProblems.logdensity_gradient_and_hessian(t::AnisotropicGaussianTarget, x)
    return (
        LogDensityProblems.logdensity(t, x), -t.inv_var .* (x .- t.μ), -Diagonal(t.inv_var)
    )
end

@testset "Execution" begin
    rng = MersenneTwister(42)
    target = GaussianTarget([3.0, -2.0])
    model = AbstractMCMC.LogDensityModel(target)

    @testset "Wasserstein (ULA)" begin
        flow = GradientFlow(Wasserstein())
        sampler = GeometricSampler(flow; dt=0.05, n_particles=100)
        @test sampler.representation isa ParticleCloud
        @test sampler.integrator isa ForwardEuler

        chain = AbstractMCMC.sample(rng, model, sampler, 200; progress=false)
        last_mean = vec(mean(chain[end].particles; dims=2))
        @test isapprox(last_mean, target.μ; atol=0.4)
    end

    @testset "FisherRao (weighted particles + ESS)" begin
        flow = GradientFlow(FisherRao())
        sampler = GeometricSampler(flow; dt=0.1, n_particles=200, ess_threshold=0.5)
        @test sampler.representation isa WeightedParticles

        chain = AbstractMCMC.sample(rng, model, sampler, 50; progress=false)
        @test all(t -> isapprox(sum(exp.(t.logweights)), 1.0; atol=1e-10), chain)
        @test all(t -> 1.0 <= t.ess <= 200.0 + 1e-8, chain)
    end

    @testset "Wasserstein ⊕ FisherRao (Strang splitting)" begin
        flow = GradientFlow(Wasserstein() ⊕ 0.5 * FisherRao())
        sampler = GeometricSampler(flow; dt=0.05, n_particles=100)
        @test sampler.representation isa WeightedParticles
        @test sampler.integrator isa Strang

        chain = AbstractMCMC.sample(rng, model, sampler, 200; progress=false)
        w = exp.(chain[end].logweights)
        weighted_mean = chain[end].particles * w
        @test isapprox(weighted_mean, target.μ; atol=0.4)
    end

    @testset "FisherRao is the Fisher-Rao flow of KL" begin
        # Samples from π have log(ρ/π) ≈ const and the weights must stay near uniform.
        # Without the log ρ term they concentrate on the mode of π.
        std_model = AbstractMCMC.LogDensityModel(GaussianTarget(zeros(2)))
        flow = GradientFlow(FisherRao())
        sampler = GeometricSampler(
            flow;
            dt=0.1,
            n_particles=300,
            representation=WeightedParticles(300; ess_threshold=0.0),
        )
        chain = AbstractMCMC.sample(rng, std_model, sampler, 50; progress=false)
        @test last(chain).ess > 0.7 * 300

        # Wasserstein ⊕ FisherRao must keep the variance of π as well as its mean.
        wfr = GeometricSampler(
            GradientFlow(Wasserstein() ⊕ 0.5 * FisherRao()); dt=0.05, n_particles=150
        )
        vars = Float64[]
        for r in 1:5
            ch = AbstractMCMC.sample(
                MersenneTwister(r), std_model, wfr, 400; progress=false
            )
            for t in ch[201:end]
                w = exp.(t.logweights)
                μ = t.particles * w
                push!(vars, sum(w' .* abs2.(t.particles .- μ)) / 2)
            end
        end
        @test isapprox(mean(vars), 1.0; atol=0.15)
    end

    @testset "Stein (SVGD)" begin
        for k in (RBFKernel(), MedianRBF())
            flow = GradientFlow(Stein(k))
            sampler = GeometricSampler(flow; dt=0.2, n_particles=60)
            chain = AbstractMCMC.sample(rng, model, sampler, 300; progress=false)

            X = chain[end].particles
            mean_est = vec(mean(X; dims=2))
            var_est = vec(var(X; dims=2))

            @test isapprox(mean_est, target.μ; atol=0.35)
            @test all(var_est .> 0.3)
        end

        # Weighted SVGD via Strang splitting
        flow_wsvgd = GradientFlow(Stein(MedianRBF()) ⊕ 0.5 * FisherRao())
        sampler = GeometricSampler(flow_wsvgd; dt=0.05, n_particles=50)
        chain = AbstractMCMC.sample(rng, model, sampler, 1000; progress=false)
        w = exp.(chain[end].logweights)
        @test all(isfinite, chain[end].particles)
        @test isapprox(chain[end].particles * w, target.μ; atol=0.4)
    end

    @testset "Bures-Wasserstein Projection (VI)" begin
        # Target: N([2.0, -1.0], diag([2.0, 0.5]))
        vi_target = AnisotropicGaussianTarget([2.0, -1.0], [0.5, 2.0])
        vi_model = AbstractMCMC.LogDensityModel(vi_target)
        true_var = inv.(vi_target.inv_var)

        # 1. FullRankGaussian projection
        flow_fr = GradientFlow(Wasserstein() ↓ FullRankGaussian())
        sampler_fr = GeometricSampler(flow_fr; dt=0.05, n_particles=100)
        chain_fr = AbstractMCMC.sample(rng, vi_model, sampler_fr, 200; progress=false)
        X_fr = chain_fr[end].particles
        @test all(isfinite, X_fr)
        @test isapprox(vec(mean(X_fr; dims=2)), vi_target.μ; atol=0.15)
        @test isapprox(vec(var(X_fr; dims=2)), true_var; rtol=0.2)

        # 2. MeanFieldGaussian projection
        flow_mf = GradientFlow(Wasserstein() ↓ MeanFieldGaussian())
        sampler_mf = GeometricSampler(flow_mf; dt=0.05, n_particles=100)
        chain_mf = AbstractMCMC.sample(rng, vi_model, sampler_mf, 200; progress=false)
        X_mf = chain_mf[end].particles
        @test all(isfinite, X_mf)
        @test isapprox(vec(mean(X_mf; dims=2)), vi_target.μ; atol=0.15)
        @test isapprox(vec(var(X_mf; dims=2)), true_var; rtol=0.2)

        # 3. Composed with FisherRao (weighted Bures-Wasserstein)
        flow_wvi = GradientFlow((Wasserstein() ↓ FullRankGaussian()) ⊕ 0.2 * FisherRao())
        sampler_wvi = GeometricSampler(flow_wvi; dt=0.05, n_particles=100)
        chain_wvi = AbstractMCMC.sample(rng, vi_model, sampler_wvi, 150; progress=false)
        w = exp.(chain_wvi[end].logweights)
        @test all(isfinite, chain_wvi[end].particles)
        @test isapprox(chain_wvi[end].particles * w, vi_target.μ; atol=0.3)
    end

    @testset "Constraints" begin
        # Simplex projection
        x = [0.2, -0.5, 2.0]
        project!(x, SimplexConstraint())
        @test all(x .>= 0)
        @test isapprox(sum(x), 1.0; atol=1e-12)

        # Box-constrained Wasserstein flow
        box = BoxConstraint([-0.5, -0.5], [0.5, 0.5])
        flow = GradientFlow(Constrained(Wasserstein(), box))
        sampler = GeometricSampler(flow; dt=0.05, n_particles=30)
        chain = AbstractMCMC.sample(rng, model, sampler, 50; progress=false)
        @test all(-0.5 .<= chain[end].particles .<= 0.5)

        # Ball-constrained Wasserstein flow
        ball = BallConstraint(1.0)
        flow_ball = GradientFlow(Constrained(Wasserstein(), ball))
        sampler_ball = GeometricSampler(flow_ball; dt=0.05, n_particles=30)
        chain_ball = AbstractMCMC.sample(rng, model, sampler_ball, 50; progress=false)
        @test all(norm(col) <= 1.0 + 1e-12 for col in eachcol(chain_ball[end].particles))
    end

    @testset "Newton flows" begin
        # Ill-conditioned target: var = [10.0, 0.1] (condition number 100)
        aniso = AnisotropicGaussianTarget([2.0, -1.0], [0.1, 10.0])
        aniso_model = AbstractMCMC.LogDensityModel(aniso)

        # 1. Newton * Wasserstein (Algorithm 2: deterministic Wasserstein Newton with affine models)
        flow_nw = GradientFlow(Newton() * Wasserstein())
        sampler_nw = GeometricSampler(flow_nw; dt=0.2, n_particles=80)
        chain_nw = AbstractMCMC.sample(rng, aniso_model, sampler_nw, 60; progress=false)
        @test all(isfinite, chain_nw[end].particles)
        @test isapprox(vec(mean(chain_nw[end].particles; dims=2)), aniso.μ; atol=0.5)

        # 2. (Newton * Wasserstein) ⊕ FisherRao (weighted Wasserstein Newton via Strang splitting)
        flow_nwf = GradientFlow((Newton() * Wasserstein()) ⊕ 0.2 * FisherRao())
        sampler_nwf = GeometricSampler(flow_nwf; dt=0.1, n_particles=80)
        chain_nwf = AbstractMCMC.sample(rng, aniso_model, sampler_nwf, 60; progress=false)
        w = exp.(chain_nwf[end].logweights)
        @test all(isfinite, chain_nwf[end].particles)
        @test isapprox(chain_nwf[end].particles * w, aniso.μ; atol=0.6)

        # 3. Newton * Stein (SVN)
        flow_svn = GradientFlow(Newton() * Stein(MedianRBF()))
        sampler_svn = GeometricSampler(flow_svn; dt=0.2, n_particles=50)
        chain_svn = AbstractMCMC.sample(rng, aniso_model, sampler_svn, 80; progress=false)
        @test all(isfinite, chain_svn[end].particles)
        @test isapprox(vec(mean(chain_svn[end].particles; dims=2)), aniso.μ; atol=0.6)

        # 4. 1st-order target without AD should error for Newton
        sampler_bad = GeometricSampler(
            GradientFlow(Newton() * Wasserstein()); dt=0.05, n_particles=10
        )
        @test_throws ArgumentError AbstractMCMC.sample(
            rng, model, sampler_bad, 5; progress=false
        )
    end

    @testset "Derivative capability check" begin
        zmodel = AbstractMCMC.LogDensityModel(ZeroOrderTarget(2))
        sampler = GeometricSampler(GradientFlow(Wasserstein()); dt=0.05, n_particles=10)
        @test_throws ArgumentError AbstractMCMC.sample(
            rng, zmodel, sampler, 5; progress=false
        )
    end
end
