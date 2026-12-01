using Test

@testset "GeometricInference.jl" begin
    include("grammar_tests.jl")
    include("execution_tests.jl")
    include("turing_tests.jl")
end
