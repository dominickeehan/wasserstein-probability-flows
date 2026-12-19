using Serialization, Statistics, LinearAlgebra
include("refine-functions.jl")
include("dro-pricing.jl")

# DLBA W1 on the products, prices and weeks of the preliminary run scored by constant-all-25.jl, tuned
# as in dlba-tuned.jl, for the pricing table of notes/pricing-subsection.tex. ARGS are the supermarket
# and optionally the number of products (all of them by default).
BLAS.set_num_threads(1)
chain = ARGS[1]



# Prices, unit-cost bases and weeks of every product, in the order constant-all-25.jl uses.
function load_prices(c)

        if !isfile("temp/bidding/out/price-grids/$c.jls")
                o = deserialize("temp/bidding/out/constant-more/$c.jls")
                return o.prices, o.typical, size(o.best, 2), o.test
        end
        r = deserialize("temp/bidding/out/price-grids/$c.jls"); prices, typical = r.prices, r.typical
        for f in ("temp/bidding/out/lambda-fresh/$c.jls", "temp/bidding/out/constant-more/$c.jls"); isfile(f) || continue; o = deserialize(f); o.test == r.test || error(c); prices = [prices o.prices]; typical = [typical; o.typical]; end

        return prices, typical, size(r.best[1], 2), r.test
end
prices, typical, H, test = load_prices(chain)
N = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : size(prices, 2)
W = size(prices, 1)
first_week = W - H + 1
costs = [0.3, 0.5, 0.7]

# Ratios ρ╱ε from last week's price (1) to equal weights (0) and radii ε over the product's price p.
ratios = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]
radii = [0.0; collect(logrange(1e-3, 1, 30))]
W1_weights = [[W1_DLBA_weights(first_week + d - 2, ρ╱ε) for ρ╱ε in ratios] for d in 1:H]

# Ratio and radius with the most profit so far. Ties take the middle radius and then the middle ratio at
# that radius, as in dlba-tuned.jl.
middle(g) = g[div(end + 1, 2)]
function middle_parameters(profit_so_far)

        tied = findall(>=(maximum(profit_so_far) - 1e-5), profit_so_far)
        k = middle(sort(unique(g[2] for g in tied)))

        return middle(sort([g[1] for g in tied if g[2] == k])), k
end



# Tuned profit of every product, test week and cost.
tuned = zeros(N, length(test), 3)
started = time()
Threads.@threads :greedy for i in 1:N

        P = zeros(Float32, H, length(ratios), length(radii), 3)
        for d in 1:H

                T = first_week + d - 2
                p = prices[1:T, i]
                y = prices[T + 1, i]
                v = sort(unique(p))
                at = [searchsortedfirst(v, z) for z in p]
                for j in eachindex(ratios)

                        q = zeros(length(v))
                        for t in 1:T; q[at[t]] += W1_weights[d][j][t]; end
                        for (k, ε) in enumerate(radii), s in 1:3

                                c = costs[s] * typical[i]
                                x = W1_DRO_price(v, q, ε * typical[i], c)[1]; P[d, j, k, s] = x <= y + 1e-9 ? x - c : 0.0

                        end
                end
        end

        # Each test week uses the ratio and radius with the most profit since tuning started.
        for s in 1:3

                profit_so_far = cumsum(Float64.(P[:, :, :, s]), dims = 1)
                for (m, d) in enumerate(test); j, k = middle_parameters(view(profit_so_far, d - 1, :, :)); tuned[i, m, s] = P[d, j, k, s]; end

        end
end
println(chain, ", ", N, " products, ", H, " decisions, ", round(Int, time() - started), " s"); flush(stdout)

N == size(prices, 2) && serialize("temp/bidding/out/dlba-preliminary/$chain.jls", (; chain, test, typical, tuned))
