using Statistics, LinearAlgebra, Printf, Profile
include("../refine-functions.jl")
include("../sparse-WPF.jl")
BLAS.set_num_threads(1)
lines = readlines("data/pricing-prices/loblaws.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list); first_week = ceil(Int, 0.25W) + 1
grid = collect(logrange(1, 1e5, 30))
function run(rows)
        n = 0
        for row in rows
                p0 = list[row][(end - W + 1):end]; typical = median(p0[1:(first_week - 1)])
                last_pairs = [Tuple{Int, Int}[] for k in 1:30]
                for T in (first_week - 1):(W - 1)
                        p = p0[1:T]; all(==(p[1]), p) && continue
                        C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
                        start = start_pairs(p); pairs = Tuple{Int, Int}[]
                        for k in 1:30
                                try; e, I, J, G = column_WPF(C, grid[k], ones(T), [start; pairs; last_pairs[k]]); pairs = [(I[q], J[q]) for q in eachindex(I) if G[q] > 1e-9]; catch; pairs = Tuple{Int, Int}[]; end
                                last_pairs[k] = pairs; n += 1
                        end
                end
        end
        n
end
run(201:202)
t0 = time(); n = run(203:210); el = time() - t0
@printf("%.3f ms per solve over %d solves\n", 1000el / n, n)
Profile.init(n = 10^7, delay = 0.0005)
@profile run(203:210)
Profile.print(format = :flat, sortedby = :count, mincount = 150, noisefloor = 2)
