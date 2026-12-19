using Statistics, LinearAlgebra, Printf
include("../../interior-point-WPF-weights.jl")
include("../sparse-WPF.jl")
BLAS.set_num_threads(1)
function level_mass(p, w); v = sort(unique(p)); [sum(w[p .== z]) for z in v]; end
for (chain, row) in (("billa", 101), ("woolworths", 101), ("konzum", 102), ("parknshop", 101))
        lines = readlines("data/pricing-prices/$chain.tsv")
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
        W = minimum(length, list)
        grid = collect(logrange(1, 1e5, 30))
        p0 = list[row][(end - W + 1):end]; typical = median(p0[1:ceil(Int, 0.25W)])
        T = W - 1; p = p0[1:T]
        C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
        # pairs of consecutive equal prices: each week with the next week of the same price
        start = Tuple{Int, Int}[]
        for i in 1:T; j = findnext(==(p[i]), p, i + 1); j === nothing || push!(start, (i, j)); end
        interior_point_WPF(C, grid[1], ones(T)); column_WPF(C, grid[1], ones(T), start)
        t_dense, t_sparse, worst, worst_level, rounds = 0.0, 0.0, 0.0, 0.0, Int[]
        previous = start
        for k in 1:30
                t0 = time(); e1 = interior_point_WPF(C, grid[k], ones(T))[2]; t_dense += time() - t0
                t0 = time(); e2, I, J, G = column_WPF(C, grid[k], ones(T), previous); r = 1; t_sparse += time() - t0
                push!(rounds, r)
                previous = unique([start; [(I[q], J[q]) for q in eachindex(I) if G[q] > 1e-9]])
                w1, w2 = max.(e1, 0) ./ sum(max.(e1, 0)), max.(e2, 0) ./ sum(max.(e2, 0))
                worst = max(worst, maximum(abs, w1 - w2)); worst_level = max(worst_level, maximum(abs, level_mass(p, w1) - level_mass(p, w2)))
        end
        @printf("%s T %d: dense %.1f ms, sparse %.1f ms per solve, rounds %s, largest weight difference %.1e, by level %.1e\n", chain, T, 1000t_dense / 30, 1000t_sparse / 30, join(rounds, ""), worst, worst_level)
end
