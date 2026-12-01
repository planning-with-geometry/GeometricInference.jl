using Test
using Random
using Statistics
using Turing
using ADTypes
using ForwardDiff
using GeometricInference

@model function gaussian_location(y)
    μ ~ Normal(0.0, 5.0)
    y ~ Normal(μ, 1.0)
end

@model function constrained_normal(y)
    μ ~ Normal(0.0, 5.0)
    σ ~ Exponential(1.0)
    y ~ Normal(μ, σ)
end

@testset "Turing extension" begin
    @testset "Direct sampling with Wasserstein (ULA)" begin
        rng = MersenneTwister(42)
        model = gaussian_location(3.0)
        sampler = GeometricSampler(
            GradientFlow(Wasserstein());
            dt=0.05,
            n_particles=40,
            ad=AutoForwardDiff(),
        )
        chain = sample(rng, model, sampler, 150; progress=false)
        μ_samples = vec(chain[:μ])
        @test length(μ_samples) == 40
        @test all(isfinite, μ_samples)
        # Posterior mean is (3.0 / 1^2) / (1/25 + 1) ≈ 2.885
        @test isapprox(mean(μ_samples), 2.885; atol=0.6)
    end

    @testset "Direct sampling with constrained parameters (unlinking)" begin
        rng = MersenneTwister(123)
        model = constrained_normal(2.0)
        sampler = GeometricSampler(
            GradientFlow(Wasserstein());
            dt=0.002,
            n_particles=30,
            ad=AutoForwardDiff(),
        )
        chain = sample(rng, model, sampler, 50; progress=false)
        σ_samples = vec(chain[:σ])
        @test length(σ_samples) == 30
        # Unlinking must map unconstrained R back to σ > 0
        @test all(>(0.0), σ_samples)
    end

    @testset "Direct sampling with Stein (SVGD)" begin
        rng = MersenneTwister(7)
        model = gaussian_location(2.0)
        sampler = GeometricSampler(
            GradientFlow(Stein(MedianRBF()));
            dt=0.1,
            n_particles=25,
            ad=AutoForwardDiff(),
        )
        chain = sample(rng, model, sampler, 100; progress=false)
        μ_samples = vec(chain[:μ])
        @test length(μ_samples) == 25
        # Posterior mean is 2.0 / (1/25 + 1) ≈ 1.923
        @test isapprox(mean(μ_samples), 1.923; atol=0.5)
    end

    @testset "Direct sampling with Wasserstein + FisherRao (WFR)" begin
        rng = MersenneTwister(99)
        model = gaussian_location(1.5)
        sampler = GeometricSampler(
            GradientFlow(SumGeometry((Wasserstein(), FisherRao())));
            dt=0.02,
            n_particles=30,
            ad=AutoForwardDiff(),
        )
        chain = sample(rng, model, sampler, 50; progress=false)
        @test length(vec(chain[:μ])) == 30
        @test all(isfinite, vec(chain[:μ]))

        # Also test resample=false keyword passthrough
        chain_unresampled = sample(
            MersenneTwister(99), model, sampler, 50; progress=false, resample=false
        )
        @test length(vec(chain_unresampled[:μ])) == 30
    end

    @testset "initial_params support" begin
        rng = MersenneTwister(11)
        model = gaussian_location(3.0)
        sampler = GeometricSampler(
            GradientFlow(Wasserstein());
            dt=0.01,
            n_particles=10,
            ad=AutoForwardDiff(),
        )
        chain = sample(
            rng, model, sampler, 5; progress=false, initial_params=InitFromParams((μ=3.0,))
        )
        @test length(vec(chain[:μ])) == 10
        @test isapprox(mean(vec(chain[:μ])), 3.0; atol=0.5)
    end

    @testset "Single-particle externalsampler integration" begin
        rng = MersenneTwister(2026)
        model = gaussian_location(3.0)
        ext = externalsampler(
            GeometricSampler(
                GradientFlow(Wasserstein());
                dt=0.05,
                n_particles=1,
                ad=AutoForwardDiff(),
            )
        )
        chain = sample(rng, model, ext, 200; progress=false)
        μ_samples = vec(chain[:μ])
        @test length(μ_samples) == 200
        @test all(isfinite, μ_samples)
    end
end
