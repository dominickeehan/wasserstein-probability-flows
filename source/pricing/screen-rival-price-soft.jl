using Distributed, Serialization, Printf, Statistics
addprocs(6)
@everywhere include("wpf-helpers.jl")

# Bidding against a price on weekly shelf prices. Each decision week a price x is set for the
# next H weeks before the shelf prices ξ of one product in those weeks are seen. Profits are per
# week, averaged over the H weeks, for H = 1, 4 and 13.
#       seller: sells one unit if x <= ξ, for a profit of (x - c) * 1{x <= ξ} (competitive
#               bidding, Friedman 1956; the switchers of Varian 1980 and Narasimhan 1988). A
#               negative cost c stands for the value of a customer lost when undercut.
#       buyer:  buys one unit worth v if x >= ξ and pays x, for a profit of (v - x) * 1{x >= ξ}
#               (a first-price bid against the price the other side accepts).
# The price that maximises the weighted expected profit over the last N prices is found by trying
# every one of them.
#       SAA:       equal weights on the last N prices (and, as SAA all, on every earlier price).
#       windowing: the last k prices.
#       smoothing: weights falling by a constant factor per week of age.
#       WPF11:     W1 penalty, distance |log ξ_i - log ξ_j|.
#       WPF22:     W2² penalty, cost d²/(j - i).
#       last:      last week's price. regular: the highest price of the last 13 weeks.
# Each method is also run on rescaled prices: every past price is divided by the regular price of
# its week (the highest price of the 13 weeks before it) and multiplied by the regular price of
# the decision week. Distances are divided by the median of the nonzero ones. Costs and values
# are shares of the median of the product's first N prices (fixed) or of the regular price of
# the decision week (tracking). Saves the price and profit of every parameter at every decision.
# This copy softens the seller's demand: the share sold at price x against the rival's price ξ is
#       1 / (1 + exp((x - ξ) / (SOFT * ξ))),
# a half at equal prices and nearly all a few SOFT below, in place of 1{x <= ξ}. The seller's
# price is the best of every scenario price times 1, 0.99, ..., 0.85. The buyer side and the last
# and regular rules are as before.
# SOFT=0.02 julia source/pricing/screen-rival-price-soft.jl COLLECTION.jls N SPACING

path, N, spacing = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])
label = replace(basename(path), "prices-" => "", ".jls" => "") * (haskey(ENV, "LOOKBACK") ? "-look" * ENV["LOOKBACK"] : "") * "-soft" * ENV["SOFT"]
@everywhere begin
        const seller_costs = [-2.0, -1.0, -0.5, 0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
        const buyer_values = [0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
        const cases = [[("seller", γ) for γ in seller_costs]; [("buyer", γ) for γ in buyer_values]]
        const lookback = parse(Int, get(ENV, "LOOKBACK", "13"))         # Weeks of the regular price (13 unless LOOKBACK is set).
        const horizons = [1, 4, 13]
        const soft = parse(Float64, ENV["SOFT"])
        const undercuts = [1.0, 0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.92, 0.9, 0.85]
        share(x, ξ) = 1 / (1 + exp((x - ξ) / (soft * ξ)))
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

        # Distinct scenario prices in increasing order with the weight on each.
        function distribution(values, w)
                order = sortperm(values)
                u, p = Float64[], Float64[]
                for i in order
                        if !isempty(u) && values[i] - u[end] <= 1e-9; p[end] += w[i]; else; push!(u, values[i]); push!(p, w[i]); end
                end
                return u, p
        end

        # Best price for the distribution (u, p). Ties go to the lower price for the seller and to
        # the higher bid for the buyer. No price with a positive expected profit gives ±Inf.
        function best_price(side, u, p, reference)
                if side == "seller"
                        best, x = 0.0, Inf
                        for j in eachindex(u), cut in undercuts
                                candidate = cut * u[j]
                                if candidate <= reference; continue; end
                                value = (candidate - reference) * sum(p[k] * share(candidate, u[k]) for k in eachindex(u))
                                if value > best + 1e-12 || (value > best - 1e-12 && candidate < x); best, x = max(best, value), candidate; end
                        end
                        return x
                else
                        head = cumsum(p)
                        best, x = 0.0, -Inf
                        for j in eachindex(u)
                                value = (reference - u[j]) * head[j]
                                if value > 1e-12 && value >= best - 1e-12; best, x = max(best, value), u[j]; end
                        end
                        return x
                end
        end
        payoff(side, x, reference, next) = side == "seller" ? (x > reference ? (x - reference) * share(x, next) : 0.0) : (x < reference && x >= next - 1e-9 ? reference - x : 0.0)
        earned(side, x, reference, nexts) = isfinite(x) ? mean(payoff(side, x, reference, next) for next in nexts) : 0.0

        function scaled_distances(values)
                D = [abs(log(a) - log(b)) for a in values, b in values]
                nonzero = filter(>(1e-9), vec(D))
                return D ./ (isempty(nonzero) ? 1.0 : median(nonzero))
        end

        # Total variation distance between the weighted and the equally weighted distribution of
        # the scenario prices.
        departure(values, w) = (T = length(values); sum(abs(sum(w[i] - 1 / T for i in 1:T if values[i] == v)) for v in unique(values)) / 2)

        # Weights of every method and parameter on the scenario prices.
        function all_weights(values)
                T = length(values)
                D = scaled_distances(values)
                C = squared_costs(D)
                return Dict("SAA" => [fill(1 / T, T)],
                            "windowing" => [window_weights(T, k) for k in window_sizes[]],
                            "smoothing" => [smoothing_weights(T, s) for s in smoothing_sizes[]],
                            "WPF11" => [wpf_weights(D, λ) for λ in penalties["WPF11"]],
                            "WPF22" => [wpf_weights(C, λ) for λ in penalties["WPF22"]])
        end

        # Profits of every method and parameter at every decision of one product, per case,
        # reference rule (1 fixed, 2 tracking) and horizon.
        function screen(name, series, N, spacing)
                decisions = (N + lookback + 1):spacing:(length(series) - maximum(horizons) + 1)
                regular = [t > lookback ? maximum(series[(t - lookback):(t - 1)]) : NaN for t in 1:length(series)]
                counts = Dict("SAA" => 1, "windowing" => length(window_sizes[]), "smoothing" => length(smoothing_sizes[]), "WPF11" => 10, "WPF22" => 10)
                out = Dict{String, Array{Float64, 5}}()
                sizes = Dict{String, Vector{Float64}}()
                for (method, K) in counts, suffix in ["", " rescaled"]
                        out[method * suffix] = zeros(length(decisions), K, length(cases), 2, length(horizons))
                        sizes[method * suffix] = zeros(K)
                end
                for method in ["SAA all", "SAA all rescaled", "clairvoyant", "last", "regular"]; out[method] = zeros(length(decisions), 1, length(cases), 2, length(horizons)); end
                prices = Dict(method => zeros(Float32, size(table, 1), size(table, 2), length(cases), 2) for (method, table) in out)
                fixed = median(series[1:N])
                for (d, t) in enumerate(decisions)
                        past = (t - N):(t - 1)
                        references = (fixed, regular[t])
                        scenarios = Dict("" => series[past], " rescaled" => series[past] ./ regular[past] .* regular[t])
                        earlier = (lookback + 1):(t - 1)
                        everything = Dict("" => series[1:(t - 1)], " rescaled" => series[earlier] ./ regular[earlier] .* regular[t])
                        function record(method, k, x, s, rule, side, reference)
                                prices[method][d, k, s, rule] = x
                                for (h, H) in enumerate(horizons); out[method][d, k, s, rule, h] = earned(side, x, reference, view(series, t:(t + H - 1))); end
                        end
                        for suffix in ["", " rescaled"]
                                values = scenarios[suffix]
                                for (method, list) in all_weights(values), (k, w) in enumerate(list)
                                        sizes[method * suffix][k] += departure(values, w) / length(decisions)
                                        u, p = distribution(values, w)
                                        for (s, (side, γ)) in enumerate(cases), rule in 1:2
                                                record(method * suffix, k, best_price(side, u, p, γ * references[rule]), s, rule, side, γ * references[rule])
                                        end
                                end
                                u, p = distribution(everything[suffix], fill(1 / length(everything[suffix]), length(everything[suffix])))
                                for (s, (side, γ)) in enumerate(cases), rule in 1:2
                                        record("SAA all" * suffix, 1, best_price(side, u, p, γ * references[rule]), s, rule, side, γ * references[rule])
                                end
                        end
                        for (s, (side, γ)) in enumerate(cases), rule in 1:2
                                reference = γ * references[rule]
                                record("last", 1, series[t - 1], s, rule, side, reference)
                                record("regular", 1, regular[t], s, rule, side, reference)
                                for (h, H) in enumerate(horizons)
                                        nexts = view(series, t:(t + H - 1))
                                        out["clairvoyant"][d, 1, s, rule, h] = side == "seller" ? maximum(earned(side, cut * x, reference, nexts) for x in nexts, cut in undercuts) : maximum(earned(side, x, reference, nexts) for x in nexts)
                                end
                        end
                end
                return name => (; out, sizes, decisions = collect(decisions), series, prices)
        end
end

collection = deserialize(path)
sizes = unique(round.(Int, exp.(range(log(2), log(N), length = 11))))[1:(end - 1)]
smooth = exp.(range(log(1.5), log(0.95 * N), length = 10))
@everywhere (window_sizes[] = $sizes; smoothing_sizes[] = $smooth)
started = time()
products = sort([(name, series) for (name, series) in collection if length(series) >= N + lookback + 100], by = p -> -length(p[2]))
results = Dict(pmap(((name, series),) -> screen(name, series, N, spacing), products))
serialize("temp/bidding/out/rival-$label-N$N-every$spacing.jls", (; label, N, spacing, cases, horizons, window_sizes = sizes, smoothing_sizes = smooth, penalties, results))
@printf("%s: %d products, %.0f s\n", label, length(results), time() - started)
