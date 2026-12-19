using Statistics, LinearAlgebra, Printf
include("../../interior-point-WPF-weights.jl")
BLAS.set_num_threads(1)
for (chain, row) in (("billa", 101), ("woolworths", 101), ("konzum", 101), ("parknshop", 101))
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list)
grid = collect(logrange(1, 1e5, 30))
p0 = list[row][(end - W + 1):end]; typical = median(p0[1:ceil(Int, 0.25W)])
T = W - 1; p = p0[1:T]
C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
for k in (1, 10, 20, 30)
        s, e, G, x = interior_point_WPF(C, grid[k], ones(T))
        big = count(>(1e-7), G); zc = count(g -> g > 1e-7, G[C .== 0])
        # pairs at equal price with an equal-price node in between
        @printf("%s T %d levels %d λ %d: flows > 1e-7 %d of %d (zero-cost %d), max other %.1e, weights > 1e-7 %d\n", chain, T, length(unique(p)), k, big, div(T*(T-1),2), zc, maximum(G[G .<= 1e-7]; init=0.0), count(>(1e-7), e))
end
end
