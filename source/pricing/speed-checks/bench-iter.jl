using Statistics, LinearAlgebra, Printf
const ITER = Ref(0)
include("ip-count.jl")
BLAS.set_num_threads(1)
for chain in ("billa", "woolworths", "konzum")
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list)
grid = collect(logrange(1, 1e5, 30))
for row in (101, 102, 103)
        p0 = list[row][(end - W + 1):end]; typical = median(p0[1:ceil(Int, 0.25W)])
        T = W - 1; p = p0[1:T]
        all(==(p[1]), p) && continue
        C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
        its = Int[]
        for k in 1:30; ITER[] = 0; interior_point_WPF(C, grid[k], ones(T)); push!(its, ITER[]); end
        @printf("%s %d T %d runs %d: iterations %s\n", chain, row, T, count(i -> p[i] != p[i-1], 2:T) + 1, join(its, " "))
end
end
