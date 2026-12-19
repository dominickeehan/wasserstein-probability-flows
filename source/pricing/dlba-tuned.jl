using Serialization, Statistics, LinearAlgebra
include("refine-functions.jl")
include("dro-pricing.jl")

# DLBA W1 and DLBA W2 on the products of one supermarket, tuned inside the job so that only the tuned
# profits are saved. Same weeks, costs, grids and tuning as constant-more.jl, price-grids-score.jl and
# refine-run.jl. ARGS are the supermarket, the products and optionally rows. Without rows the products
# are positions in the random product list (as in constant-more.jl) and with rows they are lines of the
# price file.
BLAS.set_num_threads(1)
chain, positions = ARGS[1], eval(Meta.parse(ARGS[2]))
kind = length(ARGS) >= 3 ? ARGS[3] : "list"



# Weekly prices of every product over the last W weeks, with W the shortest series at this supermarket.
list = [parse.(Float64, split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$chain.tsv")]
W = minimum(length, list)
X = reduce(hcat, [p[(end - W + 1):end] for p in list])

# The first 25% of the weeks are only collected, the next 25% tune and the last 50% are the test.
# Decision d sets the price of week first_week + d - 1 from every earlier week.
first_week = ceil(Int, 0.25W) + 1
H = W - first_week + 1
test = (ceil(Int, 0.5W) + 2 - first_week):H

# Products of this job and their unit costs, 0.3, 0.5 or 0.7 times the median price p of the first 25% of the weeks.
chosen = kind == "rows" ? collect(positions) : deserialize("temp/bidding/out/hundred-$chain.jls").thirty[positions]
prices = X[:, chosen]
typical = vec(median(prices[1:(first_week - 1), :], dims = 1))
N = length(chosen)
costs = [0.3, 0.5, 0.7]

# Ratios ρ╱ε from last week's price (1) to equal weights (0) and radii ε over the product's price p.
ratios = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]
radii = [0.0; collect(logrange(1e-3, 1, 30))]

# DLBA weights of every ratio for each decision. They depend only on the number of past weeks.
W1_weights = [[W1_DLBA_weights(first_week + d - 2, ρ╱ε) for ρ╱ε in ratios] for d in 1:H]
W2_weights = [[W2_DLBA_weights(first_week + d - 2, ρ╱ε) for ρ╱ε in ratios] for d in 1:H]


# Ratio and radius with the most profit so far. Ties take the middle radius and then the middle ratio at
# that radius, as in price-grids-score.jl and refine-score.jl.
middle(g) = g[div(end + 1, 2)]
function middle_parameters(profit_so_far)

        tied = findall(>=(maximum(profit_so_far) - 1e-5), profit_so_far)
        k = middle(sort(unique(g[2] for g in tied)))

        return middle(sort([g[1] for g in tied if g[2] == k])), k
end



# Tuned profit and chosen ratio and radius of every product, test week and cost.
W1_tuned, W2_tuned = zeros(Float32, N, length(test), 3), zeros(Float32, N, length(test), 3)
W1_choice, W2_choice = zeros(UInt8, N, length(test), 3, 2), zeros(UInt8, N, length(test), 3, 2)
started = time()
Threads.@threads :greedy for i in 1:N

        # Profit of every ratio, radius and cost in every week, rounded to Float32 like the saved profits of
        # the other methods.
        P1, P2 = zeros(Float32, H, length(ratios), length(radii), 3), zeros(Float32, H, length(ratios), length(radii), 3)
        for d in 1:H

                T = first_week + d - 2
                p = prices[1:T, i]
                y = prices[T + 1, i]
                v = sort(unique(p))
                at = [searchsortedfirst(v, z) for z in p]
                for j in eachindex(ratios)

                        q1, q2 = zeros(length(v)), zeros(length(v))
                        for t in 1:T; q1[at[t]] += W1_weights[d][j][t]; q2[at[t]] += W2_weights[d][j][t]; end
                        for (k, ε) in enumerate(radii), s in 1:3

                                c = costs[s] * typical[i]
                                x = W1_DRO_price(v, q1, ε * typical[i], c)[1]; P1[d, j, k, s] = x <= y + 1e-9 ? x - c : 0.0
                                x = W2_DRO_price(v, q2, ε * typical[i], c)[1]; P2[d, j, k, s] = x <= y + 1e-9 ? x - c : 0.0

                        end
                end
        end

        # Each test week uses the ratio and radius with the most profit since tuning started.
        for (P, tuned, choice) in ((P1, W1_tuned, W1_choice), (P2, W2_tuned, W2_choice)), s in 1:3

                profit_so_far = cumsum(Float64.(P[:, :, :, s]), dims = 1)
                for (m, d) in enumerate(test); j, k = middle_parameters(view(profit_so_far, d - 1, :, :)); tuned[i, m, s] = P[d, j, k, s]; choice[i, m, s, :] .= (j, k); end

        end
end
println(chain, " ", positions, " ", kind, ", ", round(Int, time() - started), " s"); flush(stdout)

serialize("temp/bidding/out/dlba-tuned/$chain-$kind-$(first(positions))-$(last(positions)).jls", (; chosen, test, costs, typical, ratios, radii, W1_tuned, W2_tuned, W1_choice, W2_choice))
