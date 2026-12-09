# GeometricInference.jl

**A Geometric Grammar of Probabilistic Inference**

**⚠️ This package is highly experimental. Expect breaking changes without notice.**

<img width="2175" height="744" alt="GeometricInference.jl" src="https://github.com/user-attachments/assets/001b771a-b3ab-43e6-8153-46e54a52533f" />

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://planning-with-geometry.github.io/GeometricInference.jl/stable/)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://planning-with-geometry.github.io/GeometricInference.jl/dev/)
[![Build Status](https://github.com/planning-with-geometry/GeometricInference.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/planning-with-geometry/GeometricInference.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/planning-with-geometry/GeometricInference.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/planning-with-geometry/GeometricInference.jl)

`GeometricInference.jl` is a Julia package for constructing and running probabilistic inference algorithms through the **geometry of gradient flows**.

> 📖 **Read the Paper:** This package accompanies [*Planning With Geometry: Designing Algorithms Through Probabilistic Inference*](https://www.alphaxiv.org/pdf/2611.planning-geometry-probabilistic-inference), where the first part discusses the gradient-flow perspective behind this grammar.

`GeometricInference.jl` unifies different probabilistic inference methods (such as Overdamped Langevin, Stein Variational Gradient Descent, Variational Inference, and more) using **gradient flows** over probability measures. The package holds the inference objective fixed, minimizing an energy functional such as the KL divergence to the target distribution, and varies the **metric / Onsager operator** (optionally projected onto a variational submanifold):

<p align="center">
  <img width="280" alt="Gradient flow equation" src="https://github.com/user-attachments/assets/e38aa2ff-947f-4934-8d97-a2adf0fe5c27" />
</p>

Changing the geometry yields Overdamped Langevin dynamics, SVGD, Fisher-Rao reweighting, Wasserstein-Fisher-Rao, Wasserstein Newton, Stein Variational Newton, and Bures-Wasserstein variational inference within a single compositional algebra.

---

## Architecture

`GeometricInference.jl` separates **what** inference method you want from **how** it is executed and **what** model it targets:

1. **Model**: Any target density implementing [`LogDensityProblems.jl`](https://github.com/tpapp/LogDensityProblems.jl) or [`Turing.jl`](https://turinglang.org/) (`DynamicPPL.Model`).
2. **Grammar**: A purely symbolic, inspectable AST specifying a gradient flow on probability measures.
3. **Execution**: Compiles a symbolic `GradientFlow` into a concrete [`AbstractMCMC.AbstractSampler`](https://github.com/TuringLang/AbstractMCMC.jl), automatically selecting particle representations, integrators, and specialized solvers from the geometry type.

---

## Installation

`GeometricInference.jl` is not yet registered in the Julia General registry. Install it directly from GitHub:

```julia
using Pkg
Pkg.add(url="https://github.com/planning-with-geometry/GeometricInference.jl")
```

---

## Quick Start with Turing.jl

Define a probabilistic model in `Turing.jl`, construct a geometric flow, and run inference directly with `sample`:

```julia
using Turing, ADTypes, ForwardDiff
using GeometricInference

# 1. Define a model in Turing.jl
@model function bayesian_regression(x, y)
    α ~ Normal(0.0, 5.0)
    β ~ Normal(0.0, 5.0)
    σ ~ Exponential(1.0)
    for i in eachindex(y)
        y[i] ~ Normal(α + β * x[i], σ)
    end
end

model = bayesian_regression(x, y)

# 2. Construct a geometric flow and compile it into a sampler
flow = GradientFlow(Wasserstein() ⊕ 0.5 * FisherRao())
sampler = GeometricSampler(flow; dt=0.002, n_particles=80, ad=AutoForwardDiff())

# 3. Run inference
chain = sample(model, sampler, 400)
```

See the [full Turing.jl tutorial](https://planning-with-geometry.github.io/GeometricInference.jl/dev/tutorials/turing_demo/) for the complete runnable example comparing SVGD, Wasserstein-Fisher-Rao, and ULA.

---

## The Geometric Grammar

### Core Building Blocks

| Category | Primitives | Role |
| :--- | :--- | :--- |
| **Functionals** | `KL()` | KL divergence objective to the target density (default) |
| **Base Geometries** | `Wasserstein()`, `FisherRao()`, `Stein(k)` | Transport, reweighting / birth-death, and kernelized RKHS dynamics |
| **Preconditioners** | `Newton()`, `CovPreconditioner()`, `MatrixPreconditioner(M)` | Second-order Hessian, affine-invariant covariance, or constant SPD mobility |
| **Variational Families** | `FullRankGaussian()`, `MeanFieldGaussian()`, `GaussianMixture(K)` | Parametric submanifolds for projected flows |
| **Domain Constraints** | `BoxConstraint`, `SimplexConstraint`, `BallConstraint`, `CustomConstraint` | Feasible-domain projection via `Constrained(G, c)` or `Constrain(c)` |

### Compositional Algebra

| Operation | Syntax | Meaning |
| :--- | :--- | :--- |
| **Scaling** | `α * G` | Weight a geometry by a positive scalar `α` |
| **Preconditioning** | `P * G` or `M * G` | Reshape the local metric with a preconditioner `P` or SPD matrix `M` |
| **Direct Sum** | `G₁ ⊕ G₂` (`\oplus` + Tab) | Additive Onsager operator / infimal convolution (e.g., transport + reweighting) |
| **Projection** | `G ↓ Q` (`\downarrow` + Tab) or `Project(G, Q)` | Restrict the gradient flow onto a variational family `Q` |

---

## Documentation & Tutorials

* [**Geometric Grammar**](https://planning-with-geometry.github.io/GeometricInference.jl/dev/grammar/): Full reference for functionals, geometries, preconditioners, variational families, and operator precedence.
* [**Execution Layer**](https://planning-with-geometry.github.io/GeometricInference.jl/dev/execution/): `GeometricSampler`, representations (`ParticleCloud`, `WeightedParticles`), integrators (`ForwardEuler`, `Strang`, `LieTrotter`), specialized solvers, and domain constraints.
* [**Tutorial: Bayesian Linear Regression with Turing.jl**](https://planning-with-geometry.github.io/GeometricInference.jl/dev/tutorials/turing_demo/): End-to-end `Turing.jl` example comparing SVGD, Wasserstein-Fisher-Rao, and ULA.
* [**Tutorial: Wasserstein Newton on Logistic Regression**](https://planning-with-geometry.github.io/GeometricInference.jl/dev/tutorials/wasserstein_newton_logistic/): Comparing ordinary Wasserstein flow against second-order Wasserstein Newton on an ill-conditioned posterior.

---

## Citation

If you use `GeometricInference.jl` in your research, please cite:

```bibtex
@misc{2611.planning-geometry-probabilistic-inference,
      title={Planning With Geometry: Designing Algorithms Through Probabilistic Inference},
      author={Amirabbas Asadi},
      year={2026},
      publisher={alphaXiv},
      doi={10.83249/c37a-qg13},
      url={https://www.alphaxiv.org/abs/2611.planning-geometry-probabilistic-inference},
}
```
