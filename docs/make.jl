using GeometricInference
using Documenter

DocMeta.setdocmeta!(
    GeometricInference, :DocTestSetup, :(using GeometricInference); recursive=true
)

makedocs(;
    modules=[GeometricInference],
    authors="Amirabbas Asadi",
    sitename="GeometricInference.jl",
    format=Documenter.HTML(;
        canonical="https://planning-with-geometry.github.io/GeometricInference.jl",
        edit_link="main",
        assets=String[],
    ),
    pages=["Home" => "index.md", "Grammar" => "grammar.md"],
)

deploydocs(;
    repo="github.com/planning-with-geometry/GeometricInference.jl", devbranch="main"
)
