using Distributed, Serialization, Printf, Statistics, Random
addprocs(8)
@everywhere include("wpf-helpers.jl")
@everywhere include("counted-WPF.jl")

# weekly-roll-all.jl with fine grids (55 penalties from 0.003 to 3000, 28 smoothing sizes) that contain
# the grids of 10, to compare the number and range of parameter values. As weekly-roll.jl with every earlier price kept, WPF11 only and runs of equal prices solved as one
# observation with a count (exact, see check-counted.jl). Rolling one-week version of screen-rival-price.jl on observed prices only. Every week a price is
# set from the rival's earlier prices, held for that week, scored and rolled forward one week.
# Scenarios are the last N prices, or every earlier price from N of them when EXPAND is set.
# Costs are shares of the median of the product's first N prices. Saves profits per week divided by
# that median. julia weekly-roll.jl NAME N SAMPLE FILE...
@everywhere begin
        const costs = [0.3, 0.5, 0.7]
        const expanding = haskey(ENV, "EXPAND")
        const penalties = Dict("WPF11" => exp.(range(log(0.003), log(3000), length = 55)), "WPF22" => exp.(range(log(0.03), log(3000), length = 10)))
        window_weights(T, k) = [i > T - min(k, T) ? 1 / min(k, T) : 0.0 for i in 1:T]
        function smoothing_weights(T, target)

                target >= T && return fill(1 / T, T)
                weights(β) = (w = β .^ ((T - 1):-1:0); w ./ sum(w))
                low, high = 0.0, 1.0
                for _ in 1:60; mid = (low + high) / 2; effective_size(weights(mid)) < target ? (low = mid) : (high = mid); end

                return weights((low + high) / 2)
        end

        # Price of highest weighted profit among the scenario prices, with ties going to the lower one.
        function best_price(values, w, cost)

                order = sortperm(values); tail, best, x, i = sum(w), 0.0, Inf, 1
                while i <= length(order)
                        u, mass = values[order[i]], 0.0
                        while i <= length(order) && values[order[i]] <= u + 1e-9; mass += w[order[i]]; i += 1; end
                        if (u - cost) * tail > best + 1e-12; best, x = (u - cost) * tail, u; end
                        tail -= mass
                end

                return x
        end
        profit(x, cost, ξ) = x <= ξ + 1e-9 ? x - cost : 0.0

        function roll(series, N, windows, sizes)

                scale = median(series[1:N]); weeks = (N + 5):length(series)
                counts = ["SAA all" => 1, "last" => 1, "clairvoyant" => 1, "SAA" => 1, "windowing" => length(windows), "smoothing" => length(sizes), "WPF11" => 55]
                out = Dict(m => zeros(length(weeks), K, length(costs)) for (m, K) in counts)
                for (d, t) in enumerate(weeks)
                        values = series[(expanding ? 1 : t - N):(t - 1)]; T = length(values)
                        D = [abs(log(a) - log(b)) for a in values, b in values]
                        nonzero = filter(>(1e-9), vec(D)); flat = isempty(nonzero); middle = flat ? 1.0 : median(nonzero)
                        starts = [i for i in 1:T if i == 1 || values[i] != values[i - 1]]; E = D[starts, starts] ./ middle; n_obs = Float64.(diff([starts; T + 1]))
                        spread(w) = (v = zeros(T); v[starts] .= w; v)
                        lists = ["SAA" => [fill(1 / T, T)], "last" => [window_weights(T, 1)], "windowing" => [window_weights(T, k) for k in windows], "smoothing" => [smoothing_weights(T, s) for s in sizes],
                                 "WPF11" => [flat ? fill(1 / T, T) : spread(run_weights(E, λ, n_obs)) for λ in penalties["WPF11"]]]
                        for (s, γ) in enumerate(costs)
                                c = γ * scale
                                for (m, list) in lists, (k, w) in enumerate(list); out[m][d, k, s] = profit(best_price(values, w, c), c, series[t]) / scale; end
                                earlier = series[1:(t - 1)]
                                out["SAA all"][d, 1, s] = profit(best_price(earlier, fill(1 / (t - 1), t - 1), c), c, series[t]) / scale
                                out["clairvoyant"][d, 1, s] = max(0.0, series[t] - c) / scale
                        end
                end

                return (; out, weeks = collect(weeks), length = length(series))
        end
end
name, N, sample = ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])
collection = sort([p for f in ARGS[4:end] for p in deserialize(f) if length(p[2]) >= N + 64], by = first)
chosen = length(collection) > sample ? shuffle(MersenneTwister(7), collection)[1:sample] : collection
largest = maximum(length(last(p)) for p in chosen)
windows = unique(round.(Int, exp.(range(log(1), log(largest), length = 41))))[1:(end - 1)]
sizes = exp.(range(log(1.1), log(0.95 * largest), length = 28))
started = time()
results = pmap(p -> roll(p[2], N, windows, sizes), chosen)
serialize("temp/bidding/out/weekly-grid-$name.jls", (; name, N, costs, windows, sizes, penalties, names = first.(chosen), results))
@printf("%s: %d products, %d failed solves, %.0f s\n", name, length(results), sum(fetch(@spawnat w failed_runs[]) for w in workers()), time() - started)
