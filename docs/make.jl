using GeometricInference
using Documenter
using Literate

DocMeta.setdocmeta!(
    GeometricInference, :DocTestSetup, :(using GeometricInference); recursive=true
)

# Convert Literate tutorial scripts to Documenter markdown
const TUTORIALS_DIR = joinpath(@__DIR__, "src", "tutorials")
if isdir(TUTORIALS_DIR)
    for file in readdir(TUTORIALS_DIR)
        endswith(file, ".jl") || continue
        Literate.markdown(
            joinpath(TUTORIALS_DIR, file),
            TUTORIALS_DIR;
            documenter=true,
        )
    end
end

makedocs(;
    modules=[GeometricInference],
    authors="Amirabbas Asadi",
    sitename="GeometricInference.jl",
    format=Documenter.HTML(;
        canonical="https://planning-with-geometry.github.io/GeometricInference.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
        "Grammar" => "grammar.md",
        "Execution" => "execution.md",
        "Supported Models" => "supported_models.md",
        "Tutorials" => [
            "Using with Turing models" => "tutorials/turing_demo.md",
            "Wasserstein Newton Flow" => "tutorials/wasserstein_newton_logistic.md",
            "Bures–Wasserstein" => "tutorials/variational_inference_banana.md"
        ],
    ],
)

deploydocs(;
    repo="github.com/planning-with-geometry/GeometricInference.jl", devbranch="main"
)
