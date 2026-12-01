# A Geometric Grammar of Inference

`GeometricInference.jl` separates **what** inference algorithm you want from **how** it is executed and **what** probabilistic model it targets:

1. **Model** — any target density implementing `LogDensityProblems.jl` (including Turing.jl models via `externalsampler`).
2. **Grammar (this page)** — a purely symbolic, compositional specification of a gradient flow on probability measures.
3. **Execution** — compiling a geometric specification into a concrete `AbstractMCMC` sampler (either a general fallback solver or a specialized fast solver exploiting the geometry).

---

## Mathematical Form

Every inference method in the grammar is represented as a **gradient flow** of an energy functional $\mathcal{F}(\rho)$ over a space of probability measures $\mathcal{P}(\Theta)$ equipped with a metric / Onsager operator $G_\rho$:

$$\partial_t \rho_t = - G_{\rho_t}\!\left(\frac{\delta \mathcal{F}}{\delta \rho}(\rho_t)\right)$$

optionally projected (restricted) onto a variational submanifold $\mathcal{Q} \subset \mathcal{P}(\Theta)$.

---

## Core Building Blocks

### 1. Functionals (`AbstractFunctional`)

The objective functional $\mathcal{F}(\rho)$ being minimized:

| Type | Meaning |
|---|---|
| `KL()` | Kullback–Leibler divergence $\mathrm{KL}(\rho \parallel \pi)$ (default in `GradientFlow(G)`) |

### 2. Base Geometries (`AbstractGeometry`)

Primitive metrics / Onsager operators on $\mathcal{P}(\Theta)$:

| Type | Geometry | Intuition |
|---|---|---|
| `Wasserstein()` | $W_2$ optimal transport | Particle transport along $\nabla \log \pi$ + diffusion |
| `FisherRao()` | Information / Hellinger geometry | Reweighting / birth–death dynamics |
| `Stein(k)` | Stein / RKHS geometry (`k::KernelFunctions.Kernel`) | Kernelized transport with repulsive force |

### 3. Preconditioners (`AbstractPreconditioner`)

Operators that reshape the local metric:

| Type | Meaning |
|---|---|
| `Newton()` | Second-order (Hessian / Gauss–Newton) preconditioning |
| `CovPreconditioner()` | Empirical covariance preconditioning (affine-invariant / Kalman–Wasserstein) |
| `MatrixPreconditioner(M)` | Constant positive-definite matrix $M$ (also constructed via `M * G`) |

### 4. Variational Families (`AbstractVariationalFamily`)

Submanifolds $\mathcal{Q} \subset \mathcal{P}(\Theta)$ for projected flows (variational inference):

| Type | Family |
|---|---|
| `FullRankGaussian()` | Multivariate Gaussian $\mathcal{N}(\mu, \Sigma)$ |
| `MeanFieldGaussian()` | Diagonal-covariance Gaussian |
| `GaussianMixture(K, family=FullRankGaussian())` | Mixture of $K$ Gaussians |

---

## Compositional Algebra & Unicode Syntax

Geometries combine through four algebraic operations:

| Operation | Syntax | Type | Meaning |
|---|---|---|---|
| **Scaling** | `α * G` (`α > 0`) | `ScaledGeometry` | Weight a geometry by $\alpha$ |
| **Preconditioning** | `P * G` or `M * G` | `PreconditionedGeometry` | Precondition geometry `G` with `P` or matrix `M` |
| **Direct sum** | `G₁ ⊕ G₂` (`\oplus` + Tab) | `SumGeometry` | Infimal convolution / additive Onsager operator (flattens nested sums) |
| **Projection** | `G ↓ Q` (`\downarrow` + Tab) or `Project(G, Q)` | `ProjectedGeometry` | Restrict / project flow onto variational family `Q` |

### Operator Precedence Note

In Julia, `↓` has power-level precedence (higher than `*` and `⊕`), while `*` has higher precedence than `⊕`:

- `M * G₁ ⊕ α * G₂` parses as `(M * G₁) ⊕ (α * G₂)`.
- When projecting a compound geometry, wrap the left-hand side in parentheses:
  `(G₁ ⊕ α * G₂) ↓ Q` or `Project(G₁ ⊕ α * G₂, Q)`.

---

## Examples

```julia
using LinearAlgebra
using KernelFunctions
using GeometricInference

k = SqExponentialKernel()

# 1. Unadjusted Langevin / Wasserstein gradient flow
ula = GradientFlow(Wasserstein())

# 2. Stein Variational Gradient Descent (SVGD)
svgd = GradientFlow(Stein(k))

# 3. Wasserstein–Fisher–Rao (transport + birth–death)
wfr = GradientFlow(Wasserstein() ⊕ 0.5 * FisherRao())

# 4. Variational Inference with Newton update
vi_newton = GradientFlow(KL(), (Newton() * FisherRao()) ↓ FullRankGaussian())

# 5. Stein Variational Newton (SVN)
svn = GradientFlow(Newton() * Stein(k))

# 6. Multiple Gaussian VI with SVGD repulsion between components
gmm_svgd = GradientFlow((Wasserstein() ⊕ 0.5 * Stein(k)) ↓ GaussianMixture(5))

# 7. Affine-invariant (Kalman–Wasserstein) flow
kw = GradientFlow(CovPreconditioner() * Wasserstein())

# 8. Matrix-preconditioned hybrid flow
M = Matrix(2.0I, 3, 3)
hybrid = GradientFlow(M * Wasserstein() ⊕ FisherRao() ⊕ Stein(k))
```

---

## Next Step: Execution

Because every `GradientFlow` is a pure, inspectable AST of immutable structs, the execution layer can dispatch on the exact type of `flow.geometry` to select either:
- a **general solver** (e.g. particle discretization + operator splitting for any `SumGeometry`), or
- a **specialized solver** (e.g. closed-form Bures–Wasserstein updates for `Wasserstein() ↓ FullRankGaussian()`).
