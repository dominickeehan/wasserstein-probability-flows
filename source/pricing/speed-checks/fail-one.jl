using Statistics, LinearAlgebra, Printf, Serialization
include("../refine-functions.jl")
include("../sparse-WPF.jl")
lines = readlines("data/pricing-prices/konzum.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list); first_week = ceil(Int, 0.25W) + 1
grid = collect(logrange(1, 1e5, 30))
found = false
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
                                serialize("temp/bidding/speed-checks/fail-case.jls", (; C, λ = grid[k], warm, p, row, T, k))
                                println("row $row T $T λ $k, levels ", length(unique(p)), " warm ", length(unique(warm)))
                                global found = true; break
                        end
                        last_pairs[k] = pairs
                end
                found && break
        end
        found && break
end
