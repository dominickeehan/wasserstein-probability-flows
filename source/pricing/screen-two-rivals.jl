using Distributed, Serialization, Printf, Statistics
addprocs(6)
@everywhere include("wpf-helpers.jl")

# Pricing against the cheaper of two rivals on weekly shelf prices: as screen-rival-price.jl, but
# each line of the input holds the weekly prices of two or more rival offers (the same product
# at Billa and Spar from match-chains.py, or comparable products at one chain from
# group-products.py) and the price to beat each week is the lowest of them. Weights of windowing and smoothing do not depend on the
# prices. WPF11 uses the L1 and WPF22 the L2 distance between the pairs of log prices ("WPF11
# min" and "WPF22 min" use the distance between the lower prices only). Rescaled prices divide
# each chain's past price by its own regular price of that week and multiply by its regular
# price of the decision week before the lower one is taken.
# NOMIN=1 leaves out the two "min" variants. julia source/pricing/screen-two-rivals.jl PAIRS.txt N SPACING

path, N, spacing = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])
label = replace(basename(path), "pairs-" => "", "groups-" => "group-", ".txt" => "") * (haskey(ENV, "LOOKBACK") ? "-look" * ENV["LOOKBACK"] : "")
@everywhere begin
        const seller_costs = [-2.0, -1.0, -0.5, 0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
        const buyer_values = [0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0]
        const cases = [[("seller", γ) for γ in seller_costs]; [("buyer", γ) for γ in buyer_values]]
        const lookback = parse(Int, get(ENV, "LOOKBACK", "13"))         # Weeks of the regular price (13 unless LOOKBACK is set).
        const horizons = [1, 4, 13]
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
                        tail = reverse(cumsum(reverse(p)))
                        best, x = 0.0, Inf
                        for j in eachindex(u)
                                value = (u[j] - reference) * tail[j]
                                if value > best + 1e-12; best, x = value, u[j]; end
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
        payoff(side, x, reference, next) = side == "seller" ? (x > reference && x <= next + 1e-9 ? x - reference : 0.0) : (x < reference && x >= next - 1e-9 ? reference - x : 0.0)
        earned(side, x, reference, nexts) = isfinite(x) ? mean(payoff(side, x, reference, next) for next in nexts) : 0.0

        # Distances between the rows of log prices (order 1 or 2), divided by the median nonzero one.
        function scaled_distances(logs, order)
                T = size(logs, 1)
                D = [order == 1 ? sum(abs, logs[i, :] .- logs[j, :]) : sqrt(sum(abs2, logs[i, :] .- logs[j, :])) for i in 1:T, j in 1:T]
                nonzero = filter(>(1e-9), vec(D))
                return D ./ (isempty(nonzero) ? 1.0 : median(nonzero))
        end

        # Total variation distance between the weighted and the equally weighted distribution of
        # the scenario prices.
        departure(values, w) = (T = length(values); sum(abs(sum(w[i] - 1 / T for i in 1:T if values[i] == v)) for v in unique(values)) / 2)

        # Weights of every method and parameter on the scenario pairs of prices.
        function all_weights(pairs)
                T = size(pairs, 1)
                logs = log.(pairs)
                lower = reshape(log.(minimum(pairs, dims = 2)), T, 1)
                return Dict("SAA" => [fill(1 / T, T)],
                            "windowing" => [window_weights(T, k) for k in window_sizes[]],
                            "smoothing" => [smoothing_weights(T, s) for s in smoothing_sizes[]],
                            "WPF11" => (D = scaled_distances(logs, 1); [wpf_weights(D, λ) for λ in penalties["WPF11"]]),
                            "WPF22" => (C = squared_costs(scaled_distances(logs, 2)); [wpf_weights(C, λ) for λ in penalties["WPF22"]]),
                            (haskey(ENV, "NOMIN") ? [] : ["WPF11 min" => (D = scaled_distances(lower, 1); [wpf_weights(D, λ) for λ in penalties["WPF11"]]),
                                                         "WPF22 min" => (C = squared_costs(scaled_distances(lower, 2)); [wpf_weights(C, λ) for λ in penalties["WPF22"]])])...)
        end

        # Profits of every method and parameter at every decision of one product, per case,
        # reference rule (1 fixed, 2 tracking) and horizon.
        function screen(name, both, N, spacing)
                series = vec(minimum(both, dims = 2))
                decisions = (N + lookback + 1):spacing:(length(series) - maximum(horizons) + 1)
                regulars = [t > lookback ? maximum(both[(t - lookback):(t - 1), k]) : NaN for t in 1:length(series), k in 1:size(both, 2)]
                regular = vec(minimum(regulars, dims = 2))
                counts = Dict("SAA" => 1, "windowing" => length(window_sizes[]), "smoothing" => length(smoothing_sizes[]), "WPF11" => 10, "WPF22" => 10)
                if !haskey(ENV, "NOMIN"); counts["WPF11 min"] = 10; counts["WPF22 min"] = 10; end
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
                        scenarios = Dict("" => both[past, :], " rescaled" => both[past, :] ./ regulars[past, :] .* regulars[t:t, :])
                        earlier = (lookback + 1):(t - 1)
                        everything = Dict("" => series[1:(t - 1)], " rescaled" => vec(minimum(both[earlier, :] ./ regulars[earlier, :] .* regulars[t:t, :], dims = 2)))
                        function record(method, k, x, s, rule, side, reference)
                                prices[method][d, k, s, rule] = x
                                for (h, H) in enumerate(horizons); out[method][d, k, s, rule, h] = earned(side, x, reference, view(series, t:(t + H - 1))); end
                        end
                        for suffix in ["", " rescaled"]
                                values = vec(minimum(scenarios[suffix], dims = 2))
                                for (method, list) in all_weights(scenarios[suffix]), (k, w) in enumerate(list)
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
                                        out["clairvoyant"][d, 1, s, rule, h] = maximum(earned(side, x, reference, nexts) for x in nexts)
                                end
                        end
                end
                return name => (; out, sizes, decisions = collect(decisions), series, prices, both)
        end
end

collection = Dict{String, Matrix{Float64}}()
for line in eachline(path)
        fields = split(line, '\t')
        collection[String(fields[1])] = reduce(hcat, [parse.(Float64, split(field, ',')) for field in fields[2:end]])
end
sizes = unique(round.(Int, exp.(range(log(2), log(N), length = 11))))[1:(end - 1)]
smooth = exp.(range(log(1.5), log(0.95 * N), length = 10))
@everywhere (window_sizes[] = $sizes; smoothing_sizes[] = $smooth)
started = time()
products = sort([(name, both) for (name, both) in collection if size(both, 1) >= N + lookback + 100], by = p -> -size(p[2], 1))
results = Dict(pmap(((name, both),) -> screen(name, both, N, spacing), products))
serialize("temp/bidding/out/two-$label-N$N-every$spacing.jls", (; label, N, spacing, cases, horizons, window_sizes = sizes, smoothing_sizes = smooth, penalties, results))
@printf("%s: %d products, %.0f s\n", label, length(results), time() - started)
