using Serialization, Statistics, LinearAlgebra, Random
include("refine-functions.jl")
include("ipopt-WPF.jl")
include("sparse-WPF.jl")

# WPF22 alone, for data sets that every-product-fast.jl ran with noWPF22. Same prices, distances, λ grid,
# costs and tuning as every-product-fast.jl. ARGS are the chain, the products and draw for positions in
# the random draws of draw-300.jl, rows for lines of the price file or sample for positions in a random
# order of all its lines. Saves the tuned profits by product, test week and cost.
#       julia --startup-file=no --threads=10 source/pricing/WPF22-draw.jl lidl 1:300 draw
#       julia --startup-file=no --threads=12 source/pricing/WPF22-draw.jl kaufland 1:1500 sample
BLAS.set_num_threads(1)
chain, positions, kind = ARGS[1], eval(Meta.parse(ARGS[2])), ARGS[3]



# Prices over the last W weeks, weeks, test decisions and grid as in every-product-fast.jl.
list = [parse.(Float64, split(split(line, '\t')[2])) for line in readlines("data/pricing-prices/$chain.tsv")]
const W = minimum(length, list)
const chosen = kind == "rows" ? collect(positions) :
               kind == "sample" ? randperm(MersenneTwister(1), length(list))[positions] :
               deserialize("temp/bidding/out/draw-300.jls")[chain][positions]
const prices = reduce(hcat, [p[(end - W + 1):end] for p in list[chosen]])
const first_week = ceil(Int, 0.25W) + 1
const H = W - first_week + 1
const test = (ceil(Int, 0.5W) + 2 - first_week):H
const typical = vec(median(prices[1:(first_week - 1), :], dims = 1))
const costs = [0.3, 0.5, 0.7]
const WPF22_grid = collect(logrange(1, 1e5, 30))

# Index of the parameter with the most profit so far. Ties take the middle one.
middle(g) = g[div(end + 1, 2)]
best_one(profit_so_far) = middle(findall(>=(maximum(profit_so_far) - 1e-5), profit_so_far))

# WPF_weights and WPF22_weights of every-product-fast.jl.
function WPF_weights(D, λ, n)

        m = maximum(n)
        for ρ in (1e-10, 1e-7), tolerance in (1e-10, 1e-8, 1e-6)
                try; e = counted_WPF(D, λ / m, n ./ m; tolerance = tolerance, ρ = ρ)[2]; return max.(e, 0.0) ./ sum(max.(e, 0.0)), :interior_point; catch; end
        end
        e = Ipopt_counted_WPF(D, λ / m, n ./ m)

        return e, e === nothing ? :neither : :Ipopt
end
function WPF22_weights(C, λ, start)

        try
                e, I, J, G = column_WPF(C, λ, ones(size(C, 1)), start)
                return max.(e, 0.0) ./ sum(max.(e, 0.0)), :sparse, [(I[k], J[k]) for k in eachindex(I) if G[k] > 1e-9]
        catch
        end
        w, how = WPF_weights(C, λ, ones(size(C, 1)))

        return w, how, Tuple{Int, Int}[]
end



const tuned = zeros(Float32, length(chosen), length(test), 3)
const neither = zeros(Int, length(chosen))
started = time()
Threads.@threads :greedy for i in eachindex(chosen)

        # Profit of every λ in every week, with λ = 0 (last week's price) first and λ = ∞ (equal weights) last.
        G = zeros(Float32, H, 32, 3)
        last_pairs = [Tuple{Int, Int}[] for k in 1:30]
        for d in 1:H

                T = first_week + d - 2
                p, y = prices[1:T, i], prices[T + 1, i]
                function record(k, w); for s in 1:3; c = costs[s] * typical[i]; x = best_price(p, w, c); G[d, k, s] = x <= y + 1e-9 ? x - c : 0.0; end; end
                last_week = [t == T ? 1.0 : 0.0 for t in 1:T]
                record(1, last_week); record(32, ones(T) ./ T)

                C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical[i]^2 for t in 1:T, u in 1:T]
                same = all(==(p[1]), p)
                neighbour = last_week
                start = same ? Tuple{Int, Int}[] : start_pairs(p)
                pairs = Tuple{Int, Int}[]
                for k in 1:30

                        if same
                                w, how = fill(1 / T, T), :interior_point
                        else
                                w, how, pairs = WPF22_weights(C, WPF22_grid[k], [start; pairs; last_pairs[k]])
                                last_pairs[k] = pairs
                        end
                        if how == :neither; w = neighbour; neither[i] += 1; end
                        record(k + 1, w)
                        neighbour = w

                end
        end
        for s in 1:3

                profit_so_far = cumsum(Float64.(G[:, :, s]), dims = 1)
                for (j, d) in enumerate(test); tuned[i, j, s] = G[d, best_one(view(profit_so_far, d - 1, :)), s]; end

        end
end
println(chain, " ", kind, " ", positions, ", ", length(chosen), " products, ", H, " decisions, ", round(Int, time() - started), " s, solves by the neighbouring λ ", sum(neither))

mkpath("temp/bidding/out/WPF22")
serialize("temp/bidding/out/WPF22/$chain-$kind-$(first(positions))-$(last(positions)).jls", (; chain, kind, chosen, W, test, tuned))
