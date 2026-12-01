module GrammarTests

using Test
using LinearAlgebra
using KernelFunctions
using GeometricInference

@testset "Geometric Grammar" begin
    k = SqExponentialKernel()

    @testset "1. VI with Newton update" begin
        flow = GradientFlow(KL(), (Newton() * FisherRao()) ↓ FullRankGaussian())
        @test flow isa GradientFlow{KL,<:ProjectedGeometry}
        @test flow.geometry.geometry isa PreconditionedGeometry{Newton,FisherRao}
        @test flow.geometry.family isa FullRankGaussian
        @test Project(Newton() * FisherRao(), FullRankGaussian()) == flow.geometry
    end

    @testset "2. SVGD with Newton update (SVN)" begin
        flow = GradientFlow(Newton() * Stein(k))
        @test flow.functional isa KL
        @test flow.geometry isa PreconditionedGeometry{Newton,<:Stein}
        @test flow.geometry.geometry.kernel === k
    end

    @testset "3. Multiple Gaussian VI with SVGD repulsion" begin
        flow = GradientFlow((Wasserstein() ⊕ 0.5 * Stein(k)) ↓ GaussianMixture(5))
        @test flow.geometry isa ProjectedGeometry{<:SumGeometry,<:GaussianMixture}
        @test flow.geometry.family.n_components == 5
        g1, g2 = flow.geometry.geometry.geometries
        @test g1 isa Wasserstein
        @test g2 isa ScaledGeometry{Float64,<:Stein}
        @test g2.weight == 0.5
    end

    @testset "Matrix preconditioning & sum flattening" begin
        M = Matrix(2.0I, 3, 3)
        g = M * Wasserstein() ⊕ FisherRao() ⊕ Stein(k)
        @test g isa SumGeometry
        @test length(g.geometries) == 3
        @test g.geometries[1] isa PreconditionedGeometry{<:MatrixPreconditioner,Wasserstein}
    end

    @testset "Validation" begin
        @test_throws ArgumentError (-1.0) * FisherRao()
        @test_throws ArgumentError GaussianMixture(0)
    end
end

end
