using Statistics, LinearAlgebra, Printf
include("../refine-functions.jl")
include("../sparse-WPF.jl")
const ITER = Ref(0)
lines = readlines("data/pricing-prices/konzum.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list); first_week = ceil(Int, 0.25W) + 1
grid = collect(logrange(1, 1e5, 30))
fails = 0; shown = 0; lambdas = Int[]; dense_ok = 0; dense_retry = 0; sparse_retry = 0
for row in 201:260
        p0 = list[row][(end - W + 1):end]; typical = median(p0[1:(first_week - 1)])
        last_pairs = [Tuple{Int, Int}[] for k in 1:30]
        for T in (first_week - 1):(W - 1)
                p = p0[1:T]; all(==(p[1]), p) && continue
                C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
                start = start_pairs(p); pairs = Tuple{Int, Int}[]
                for k in 1:30
                        warm = [start; pairs; last_pairs[k]]
                        try
                                e, Is, Js, G = column_WPF(C, grid[k], ones(T), warm); pairs = [(Is[q], Js[q]) for q in eachindex(Is) if G[q] > 1e-9]
                        catch
                                global fails += 1; push!(lambdas, k); pairs = Tuple{Int, Int}[]
                                try; interior_point_WPF(C, grid[k], ones(T)); global dense_ok += 1
                                catch; global dense_retry += 1; end
                                ok = false
                                for ρ in (1e-10, 1e-7), tol in (1e-10, 1e-8, 1e-6)
                                        try; column_WPF(C, grid[k], ones(T), warm; ρ = ρ, tolerance = tol); ok = true; break; catch; end
                                end
                                ok && (global sparse_retry += 1)
                        end
                        last_pairs[k] = pairs
                end
        end
end
println("failures $fails, at λ index ", sort(unique(lambdas)), "; dense default solves $dense_ok of them, dense needs retries $dense_retry; sparse with the WPF_weights retries solves $sparse_retry")
