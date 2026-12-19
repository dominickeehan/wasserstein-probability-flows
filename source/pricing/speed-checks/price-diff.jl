using Statistics, LinearAlgebra, Printf
include("../refine-functions.jl")
include("../sparse-WPF.jl")
BLAS.set_num_threads(1)
objective(x, G, C, λ) = -sum(log, x) + λ * sum(C .* G)
for (chain, rows) in (("konzum", 101:110),)
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list); first_week = ceil(Int, 0.25W) + 1
grid = collect(logrange(1, 1e5, 30))
for row in rows
        p0 = list[row][(end - W + 1):end]; typical = median(p0[1:(first_week - 1)])
        last_pairs = [Tuple{Int, Int}[] for k in 1:30]
        for T in (first_week - 1):(W - 1)
                p = p0[1:T]; all(==(p[1]), p) && continue
                C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
                start = start_pairs(p); pairs = Tuple{Int, Int}[]
                for k in 1:30
                        s1, e1, G1, x1 = interior_point_WPF(C, grid[k], ones(T))
                        local e2, I, J, G
                        try; e2, I, J, G = column_WPF(C, grid[k], ones(T), [start; pairs; last_pairs[k]]); catch; continue; end
                        pairs = [(I[q], J[q]) for q in eachindex(I) if G[q] > 1e-9]; last_pairs[k] = pairs
                        w1 = max.(e1, 0) ./ sum(max.(e1, 0)); w2 = max.(e2, 0) ./ sum(max.(e2, 0))
                        x1p = [best_price(p, w1, c * typical) for c in (0.3, 0.5, 0.7)]; x2p = [best_price(p, w2, c * typical) for c in (0.3, 0.5, 0.7)]
                        if x1p != x2p
                                Gm = zeros(T, T); for q in eachindex(I); Gm[I[q], J[q]] = G[q]; end
                                # x of the sparse solution
                                x2 = [ (t > 0 ? 0.0 : 0.0) for t in 1:T]
                                @printf("%s %d T %d λ %d: prices %s vs %s, weights diff %.1e, objective old %.12f sparse %.12f\n", chain, row, T, k, x1p, x2p, maximum(abs, w1 - w2), objective(x1, G1, C, grid[k]), -sum(log, (e2 .+ vec(sum(Gm, dims = 2)))) + grid[k] * sum(C .* Gm))
                                v = sort(unique(p)); println("    level masses old ", round.([sum(w1[p .== z]) for z in v], sigdigits = 6), " new ", round.([sum(w2[p .== z]) for z in v], sigdigits = 6), " levels ", v)
                        end
                end
        end
end
end
