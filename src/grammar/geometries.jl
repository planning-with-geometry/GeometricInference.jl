abstract type AbstractGeometry end

struct Wasserstein <: AbstractGeometry end
struct FisherRao <: AbstractGeometry end

struct Stein{K<:KernelFunctions.Kernel} <: AbstractGeometry
    kernel::K
end
