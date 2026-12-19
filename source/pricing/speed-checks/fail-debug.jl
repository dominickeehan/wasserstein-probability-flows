using Serialization, LinearAlgebra
include("sparse-debug.jl")
c = deserialize("temp/bidding/speed-checks/fail-case.jls")
T = size(c.C, 1)
chosen = falses(T, T); I = Int[]; J = Int[]
for (i, j) in c.warm; if !chosen[i, j]; chosen[i, j] = true; push!(I, i); push!(J, j); end; end
o = sortperm(collect(zip(J, I))); I, J = I[o], J[o]
println("pairs ", collect(zip(I, J)))
println("prices ", c.p)
DEBUG[] = true
try; sparse_interior_point_WPF(c.C, c.λ, ones(T), I, J; ρ = 1e-10); catch err; println(err); end
