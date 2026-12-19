using Distributed, Serialization, Printf, Statistics
addprocs(6)
@everywhere include("wpf-helpers.jl")

# Competitive bidding against a rival's price (Friedman 1956) on weekly shelf prices. Each week a
# seller with unit cost c sets a price x before seeing the rival's price ξ and sells one unit if
# x <= ξ, for a profit of (x - c) * 1{x <= ξ}. The rival's prices are one product's weekly shelf
# prices at Dominick's (temp/purchase-timing/data/prices-CATEGORY.jls, see prepare-prices.jl). The
# price that maximises the weighted expected profit over the last N prices is found by trying
# every past price. The unit cost is a share γ of the median of the product's first N prices.
#       SAA:       equal weights on the last N prices (and, as SAA all, on every earlier price).
#       windowing: the last k prices.
#       smoothing: weights falling by a constant factor per week of age.
#       WPF11:     W1 penalty, distance |log ξ_i - log ξ_j|.
#       WPF22:     W2² penalty, cost d²/(j - i).
# Distances are divided by the median of the nonzero ones. Saves the profit of every parameter at
# every decision.
# julia source/pricing/screen-bids.jl CATEGORY N STEP

category, N, spacing = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])
@everywhere begin
        const cost_shares = [0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
        const window_sizes = Ref(Int[])
        const smoothing_sizes = Ref(Float64[])
        const penalties = Dict("WPF11" => exp.(range(log(0.03), log(300), length = 10)), "WPF22" => exp.(range(log(0.03), log(3000), length = 10)))

        window_weights(T, k) = [i > T - k ? 1 / k : 0.0 for i in 1:T]
        function smoothing_weights(T, target)
                weights(β) = (w = β .^ ((T - 1):-1:0); w ./ sum(w))
                low, high = 0.0, 1.0
                for _ in 1:60; mid = (low + high) / 2; effective_size(weights(mid)) < target ? (low = mid) : (high = mid); end
                return weights((low + high) / 2)
        end

        # Best price for the weights w on the past prices and its profit at the next price.
        function profit(prices, w, c, next)
                best, x = 0.0, Inf
                for candidate in unique(prices)
                        if candidate <= c; continue; end
                        value = (candidate - c) * sum(w[i] for i in eachindex(prices) if prices[i] >= candidate)
                        if value > best + 1e-12 || (abs(value - best) <= 1e-12 && candidate < x); best, x = value, candidate; end
                end
                return x <= next ? x - c : 0.0
        end

        # Profits of every method and parameter at every decision of one product, per cost share.
        function screen(name, series, N, spacing)
                decisions = (N + 1):spacing:length(series)
                out = Dict{String, Array{Float64, 3}}()
                counts = Dict("SAA" => 1, "SAA all" => 1, "clairvoyant" => 1, "windowing" => length(window_sizes[]), "smoothing" => length(smoothing_sizes[]), "WPF11" => 10, "WPF22" => 10)
                for (method, K) in counts; out[method] = zeros(length(decisions), K, length(cost_shares)); end
                unit = median(series[1:N])
                for (d, t) in enumerate(decisions)
                        pool, next = series[(t - N):(t - 1)], series[t]
                        D = [abs(log(a) - log(b)) for a in pool, b in pool]
                        nonzero = filter(>(0), vec(D))
                        D ./= isempty(nonzero) ? 1.0 : median(nonzero)
                        weights = Dict{String, Vector{Vector{Float64}}}()
                        weights["SAA"] = [fill(1 / N, N)]
                        weights["windowing"] = [window_weights(N, k) for k in window_sizes[]]
                        weights["smoothing"] = [smoothing_weights(N, s) for s in smoothing_sizes[]]
                        weights["WPF11"] = [wpf_weights(D, λ) for λ in penalties["WPF11"]]
                        weights["WPF22"] = (C = squared_costs(D); [wpf_weights(C, λ) for λ in penalties["WPF22"]])
                        for (s, γ) in enumerate(cost_shares)
                                c = γ * unit
                                for (method, list) in weights, (k, w) in enumerate(list); out[method][d, k, s] = profit(pool, w, c, next); end
                                out["SAA all"][d, 1, s] = profit(series[1:(t - 1)], fill(1 / (t - 1), t - 1), c, next)
                                out["clairvoyant"][d, 1, s] = max(next - c, 0.0)
                        end
                end
                return name => out
        end
end

collection = deserialize("temp/purchase-timing/data/prices-$category.jls")
sizes = unique(round.(Int, exp.(range(log(2), log(N), length = 11))))[1:(end - 1)]
smooth = exp.(range(log(1.5), log(0.95 * N), length = 10))
@everywhere (window_sizes[] = $sizes; smoothing_sizes[] = $smooth)
started = time()
products = [(name, series) for (name, series) in collection if length(series) >= N + 100]
results = Dict(pmap(((name, series),) -> screen(name, series, N, spacing), products))
serialize("temp/bidding/out/screen-$category-N$N-every$spacing.jls", (; category, N, spacing, cost_shares, window_sizes = sizes, smoothing_sizes = smooth, penalties, results))
@printf("%s: %d products, %.0f s\n", category, length(results), time() - started)
