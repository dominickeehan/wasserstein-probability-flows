using Distributed, Serialization, Printf, Statistics
addprocs(8)
@everywhere include("wpf-helpers.jl")
@everywhere include("counted-WPF.jl")

# Pricing against a rival's shelf price with the design fixed on 17 December 2026. Each week a price is set
# from all earlier prices, scored on that week's price and rolled forward one week. First 25% of a chain's
# weeks only collect prices, the next 25% tune and the last 50% test (see weekly-final-score.jl).
# Every method has 10 values plus the last price only and equal weights. WPF11 penalties are 0.01 to 100
# over the median distance between two earlier prices. Smoothing gives a share of 0.001 to 0.5 of the weight
# left to each price in turn from the newest. Unit costs are shares of the median price while collecting.
# julia weekly-final.jl CHAIN...
@everywhere begin
        const costs = [0.3, 0.5, 0.7]
        const penalties = [10.0^k for k in range(-2, 2, length = 10)]
        const shares = [10.0^k for k in range(-3, 0, length = 11)][1:10]
        last_weights(T, k) = [i > T - min(k, T) ? 1 / min(k, T) : 0.0 for i in 1:T]
        smoothing_weights(T, α) = (w = (1 - α) .^ ((T - 1):-1:0); w ./ sum(w))

        # Price of highest weighted profit among the scenario prices, with ties going to the lower one.
        function best_price(values, order, w, cost)

                tail, best, x, i = sum(w), 0.0, Inf, 1
                while i <= length(order)
                        u, mass = values[order[i]], 0.0
                        while i <= length(order) && values[order[i]] <= u + 1e-9; mass += w[order[i]]; i += 1; end
                        if (u - cost) * tail > best + 1e-12; best, x = (u - cost) * tail, u; end
                        tail -= mass
                end

                return x
        end
        profit(x, cost, ξ) = x <= ξ + 1e-9 ? x - cost : 0.0

        # Profits per week, with the weeks of a chain counted from its longest series.
        function roll(series, W, first_week, windows)

                shift = W - length(series); typical = median(series[1:(first_week - 1 - shift)]); weeks = first_week:W
                out = Dict(m => zeros(length(weeks), K, 3) for (m, K) in ("last" => 1, "SAA" => 1, "clairvoyant" => 1, "windowing" => length(windows), "smoothing" => 10, "WPF11" => 10))
                for (d, week) in enumerate(weeks)
                        t = week - shift; values = series[1:(t - 1)]; T = t - 1; order = sortperm(values)
                        starts = [i for i in 1:T if i == 1 || values[i] != values[i - 1]]; n_obs = Float64.(diff([starts; T + 1])); flat = length(starts) == 1
                        distances = [abs(values[i] - values[j]) for j in 2:T for i in 1:(j - 1) if abs(values[i] - values[j]) > 1e-9]
                        spread(w) = (v = zeros(T); v[starts] .= w; v)
                        E = flat ? zeros(1, 1) : [abs(values[i] - values[j]) / median(distances) for i in starts, j in starts]
                        lists = ["last" => [last_weights(T, 1)], "SAA" => [fill(1 / T, T)], "windowing" => [last_weights(T, k) for k in windows], "smoothing" => [smoothing_weights(T, α) for α in shares],
                                 "WPF11" => [flat ? fill(1 / T, T) : spread(run_weights(E, λ, n_obs)) for λ in penalties]]
                        for (s, γ) in enumerate(costs)
                                for (m, list) in lists, (k, w) in enumerate(list); out[m][d, k, s] = profit(best_price(values, order, w, γ * typical), γ * typical, series[t]) / typical; end
                                out["clairvoyant"][d, 1, s] = max(0.0, series[t] - γ * typical) / typical
                        end
                end

                return out
        end
end
for chain in ARGS
        started = time(); failed = sum(fetch(@spawnat w failed_runs[]) for w in workers())
        list = [String(n) => parse.(Float64, split(p)) for (n, p) in (split(line, '\t') for line in eachline("data/pricing-prices/full/$chain.tsv"))]
        W = maximum(length(last(p)) for p in list); first_week = ceil(Int, 0.25W) + 1; windows = unique(round.(Int, exp.(range(log(2), log(0.95W), length = 10))))
        results = pmap(p -> roll(last(p), W, first_week, windows), list)
        serialize("temp/bidding/out/final-$chain.jls", (; chain, W, first_week, costs, windows, shares, penalties, names = first.(list), changes = [count(!=(0), diff(last(p))) for p in list], results))
        @printf("%s: %d products, %d weeks, %d failed solves, %.0f s\n", chain, length(list), W, sum(fetch(@spawnat w failed_runs[]) for w in workers()) - failed, time() - started); flush(stdout)
end
