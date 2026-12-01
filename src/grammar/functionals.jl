abstract type AbstractFunctional end

"""
    KL()

Kullback–Leibler divergence ``\\mathrm{KL}(\\rho \\parallel \\pi)`` (default energy functional).
"""
struct KL <: AbstractFunctional end
