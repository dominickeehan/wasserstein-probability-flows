using Statistics, LinearAlgebra, Printf
include("../../interior-point-WPF-weights.jl")
include("sparse-WPF.jl")
BLAS.set_num_threads(1)
chain, row = "billa", 101
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list)
grid = collect(logrange(1, 1e5, 30))
p0 = list[row][(end - W + 1):end]; typical = median(p0[1:ceil(Int, 0.25W)])
T = W - 1; p = p0[1:T]
C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
start = Tuple{Int, Int}[]
for i in 1:T; j = findnext(==(p[i]), p, i + 1); j === nothing || push!(start, (i, j)); end
previous = start
for k in (5, 10, 20, 25)
        cost_scale = 1 + grid[k] * maximum(C)
        # one restricted solve on the warm pairs, then list what pricing would add
        prev = column_WPF(C, grid[k - 1], ones(T), start)
        warm = unique([start; [(prev[4][q], prev[5][q]) for q in eachindex(prev[4]) if prev[6][q] > 1e-9]])
        I = [a for (a, b) in warm]; J = [b for (a, b) in warm]; o = sortperm(collect(zip(J, I))); I, J = I[o], J[o]
        s, e, G, x, y = sparse_interior_point_WPF(C, grid[k], ones(T), I, J)
        rc = [(λc = grid[k] * C[i, j] - y[j] + y[T + i]) / cost_scale for j in 2:T for i in 1:(j - 1) if !((i, j) in warm)]
        full = interior_point_WPF(C, grid[k], ones(T))
        Gf = full[3]
        missing_flow = maximum(Gf[i, j] for j in 2:T for i in 1:(j - 1) if !((i, j) in warm))
        @printf("λ %d: warm %d pairs, reduced costs below 0: %d, below 1e-8: %d, smallest %.1e; full solve's largest flow outside %.1e; weights diff %.1e\n", k, length(warm), count(<(0), rc), count(<(1e-8), rc), minimum(rc), missing_flow, maximum(abs, e ./ sum(e) - full[2] ./ sum(full[2])))
end
