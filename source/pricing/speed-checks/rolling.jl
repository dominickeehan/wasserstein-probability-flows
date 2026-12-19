using Statistics, LinearAlgebra, Printf
include("../../interior-point-WPF-weights.jl")
include("sparse-WPF.jl")
BLAS.set_num_threads(1)
for (chain, row, every) in (("billa", 101, 10), ("woolworths", 102, 10), ("konzum", 102, 5))
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list); first_week = ceil(Int, 0.25W) + 1
grid = collect(logrange(1, 1e5, 30))
p0 = list[row][(end - W + 1):end]; typical = median(p0[1:(first_week - 1)])
column_WPF(ones(3, 3), 1.0, ones(3), Tuple{Int,Int}[])
last_set = [Tuple{Int, Int}[] for k in 1:30]
rounds = zeros(Int, 4); global failed = 0; t_sparse = 0.0; t_dense = 0.0; worst = 0.0
for T in (first_week - 1):(W - 1)
        p = p0[1:T]
        all(==(p[1]), p) && continue
        C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
        start = Tuple{Int, Int}[]
        for i in 1:T; j = findnext(==(p[i]), p, i + 1); j === nothing || push!(start, (i, j)); end
        # the newest week from the latest week of every other price
        for z in unique(p); i = findlast(==(z), p[1:(T - 1)]); (i === nothing || z == p[T]) || push!(start, (i, T)); end
        previous = Tuple{Int, Int}[]
        for k in 1:30
                warm = unique([start; previous; last_set[k]])
                t0 = time()
                local s, e, x, I, J, G, r
                try
                        s, e, x, I, J, G, r = column_WPF(C, grid[k], ones(T), warm)
                catch err
                        global failed += 1; println("  failed at T $T λ $k: ", sprint(showerror, err)[1:min(end, 80)])
                        e = interior_point_WPF(C, grid[k], ones(T))[2]; I, J, G, r = Int[], Int[], Float64[], 4
                end
                t_sparse += time() - t0
                rounds[min(r, 4)] += 1
                previous = [(I[q], J[q]) for q in eachindex(I) if G[q] > 1e-9]
                last_set[k] = previous
                if T % every == 0
                        t0 = time(); e1 = interior_point_WPF(C, grid[k], ones(T))[2]; t_dense += time() - t0
                        worst = max(worst, maximum(abs, e1 ./ sum(e1) - e ./ sum(e)))
                end
        end
end
@printf("%s: failed %d, rounds 1/2/3/4+ %s, sparse %.1f s for all decisions; weights diff %.1e\n", chain, failed, rounds, t_sparse, worst)
end
