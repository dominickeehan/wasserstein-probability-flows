using Statistics, LinearAlgebra, Printf
include("../refine-functions.jl")
BLAS.set_num_threads(1)
lines = readlines("data/pricing-prices/billa.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list)
p0 = list[101][(end - W + 1):end]
typical = median(p0[1:46])
grid = collect(logrange(1, 1e5, 30))
for T in (64, 128, 183)
        p = p0[1:T]
        C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
        counted_WPF(C, grid[15], ones(T))
        t0 = time(); for k in 1:30; counted_WPF(C, grid[k], ones(T)); end; el = time() - t0
        # time of the dense factorizations alone
        S = Matrix(Symmetric(randn(T + 1, T + 1))) ; S = S * S' + I; K = triu(randn(T, T))
        t1 = time(); for r in 1:200; F = cholesky!(Symmetric(copy(S))); KK = copy(K); lauum!(KK); end; fact = (time() - t1) / 200
        @printf("T %d: %.1f ms per solve, factorizations %.3f ms per iteration, runs %d\n", T, 1000el / 30, 1000fact, length(price_runs(p)[1]))
end
