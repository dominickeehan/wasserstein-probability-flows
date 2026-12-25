using Serialization, Statistics
include("dro-pricing.jl")

# DLBA W1 alone on the random products of draw-300.jl at one chain, for chains that every-product-fast.jl
# ran with noDLBA. Same prices, weights, ratios, radii, costs and tuning as every-product-fast.jl.
# ARGS are the chain and the positions in the draw. Saves the tuned profits by product, test week and cost.
#       julia --startup-file=no --threads=10 source/pricing/DLBA-W1-draw.jl fuelwatch182 1:300
chain, positions = ARGS[1], eval(Meta.parse(ARGS[2]))



# Prices over the last W weeks, weeks, test decisions and grids as in every-product-fast.jl.
list = [parse.(Float64, split(split(line, '\t')[2])) for line in readlines("data/pricing-prices/$chain.tsv")]
const W = minimum(length, list)
const chosen = deserialize("temp/bidding/out/draw-300.jls")[chain][positions]
const prices = reduce(hcat, [p[(end - W + 1):end] for p in list[chosen]])
const first_week = ceil(Int, 0.25W) + 1
const H = W - first_week + 1
const test = (ceil(Int, 0.5W) + 2 - first_week):H
const typical = vec(median(prices[1:(first_week - 1), :], dims = 1))
const costs = [0.3, 0.5, 0.7]
const ratios = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]
const radii = [0.0; collect(logrange(1e-3, 1, 30))]
const weights = [[W1_DLBA_weights(first_week + d - 2, ρ╱ε) for ρ╱ε in ratios] for d in 1:H]

# Ratio and radius with the most profit so far. Ties take the middle radius and then the middle ratio.
middle(g) = g[div(end + 1, 2)]
function best_two(profit_so_far)

        tied = findall(>=(maximum(profit_so_far) - 1e-5), profit_so_far)
        k = middle(sort(unique(g[2] for g in tied)))

        return middle(sort([g[1] for g in tied if g[2] == k])), k
end



const tuned = zeros(Float32, length(chosen), length(test), 3)
started = time()
Threads.@threads :greedy for i in eachindex(chosen)

        P = zeros(Float32, H, length(ratios), length(radii), 3)
        for d in 1:H

                T = first_week + d - 2
                p, y = prices[1:T, i], prices[T + 1, i]
                v = sort(unique(p))
                at = [searchsortedfirst(v, z) for z in p]
                for j in eachindex(ratios)

                        q = zeros(length(v))
                        for t in 1:T; q[at[t]] += weights[d][j][t]; end
                        for (k, ε) in enumerate(radii), s in 1:3

                                c = costs[s] * typical[i]
                                x = W1_DRO_price(v, q, ε * typical[i], c)[1]
                                P[d, j, k, s] = x <= y + 1e-9 ? x - c : 0.0

                        end
                end
        end
        for s in 1:3

                profit_so_far = cumsum(Float64.(P[:, :, :, s]), dims = 1)
                for (j, d) in enumerate(test); a, k = best_two(view(profit_so_far, d - 1, :, :)); tuned[i, j, s] = P[d, a, k, s]; end

        end
end
println(chain, ", ", length(chosen), " products, ", H, " decisions, ", round(time() - started, digits = 1), " s")

mkpath("temp/bidding/out/DLBA-W1")
serialize("temp/bidding/out/DLBA-W1/$chain-draw-$(first(positions))-$(last(positions)).jls", (; chain, chosen, W, test, tuned))
