using Statistics, LinearAlgebra, Printf
include("../../interior-point-WPF-weights.jl")
include("sparse-WPF.jl")
include("../refine-functions.jl")
BLAS.set_num_threads(1)
chain, row = "konzum", 102
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list); first_week = ceil(Int, 0.25W) + 1
grid = collect(logrange(1, 1e5, 30))
p0 = list[row][(end - W + 1):end]; typical = median(p0[1:(first_week - 1)])
objective(x, G, C, λ) = -sum(log, x) + λ * sum(C .* G)
for T in (first_week - 1):5:(W - 1), k in 1:30
        p = p0[1:T]
        C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
        start = Tuple{Int, Int}[]
        for i in 1:T; j = findnext(==(p[i]), p, i + 1); j === nothing || push!(start, (i, j)); end
        s1, e1, G1, x1 = interior_point_WPF(C, grid[k], ones(T))
        s2, e2, x2, I, J, G, r = column_WPF(C, grid[k], ones(T), start)
        Gm = zeros(T, T); for q in eachindex(I); Gm[I[q], J[q]] = G[q]; end
        d = maximum(abs, e1 ./ sum(e1) - e2 ./ sum(e2))
        if d > 1e-6
                w1, w2 = e1 ./ sum(e1), e2 ./ sum(e2)
                prices = [best_price(p, w, c * typical) for w in (w1, w2), c in (0.3, 0.5, 0.7)]
                @printf("T %d λ %d: weights diff %.1e, x diff %.1e, objectives %.12f %.12f, prices %s, runs %d\n", T, k, d, maximum(abs, x1 - x2), objective(x1, G1, C, grid[k]), objective(x2, Gm, C, grid[k]), prices[1, :] == prices[2, :] ? "same" : "DIFFER", length(price_runs(p)[1]))
                big = findall(abs.(w1 - w2) .> 1e-6)
                println("   weeks ", big, " prices ", p[big], " old ", round.(w1[big], sigdigits = 4), " new ", round.(w2[big], sigdigits = 4), " last price ", p[end])
        end
end
