using Serialization, Printf, Statistics, Random
include("wpf-helpers.jl")

# Bidding for product of the month in the Swedish generic medicine auctions. Each month a supplier
# with unit cost c bids a price x for one package-size group and sells if x is at or below the
# lowest price ξ of the other suppliers (the winning price on the list), for (x - c) * 1{x <= ξ}.
# Bids for month t are due when the winning prices up to month t - 1 are public. Scenarios are all
# earlier winning prices. Costs are shares of the median winning price of the last 24 months and
# profits are divided by that median, so that every month of every group counts alike.
# Saves the profit of every parameter. julia -t 4 pricing.jl PRICES NAME FIRST_MONTHS SAMPLE
path, label, N, sample_size = ARGS[1], ARGS[2], parse(Int, ARGS[3]), parse(Int, ARGS[4])
const costs = [0.0, 0.3, 0.5, 0.7]
const holds = [1, 3]
const penalties = Dict("WPF11" => exp.(range(log(0.03), log(300), length = 10)), "WPF22" => exp.(range(log(0.03), log(3000), length = 10)))

# Lowest price per month of each group with a product of the month in every month of 2018 to 2026
# and at least two companies on average.
months = ["$y-" * lpad(m, 2, '0') for y in 2018:2026 for m in 1:12]
at = Dict(m => i for (i, m) in enumerate(months))
winner = Dict{String, Vector{Float64}}(); firms = Dict{String, Vector{Set{String}}}()
for line in eachline(path)
        month, group, status, company, origin, price = split(line, '\t')
        haskey(at, month) || continue
        p = parse(Float64, price); p > 0 || continue
        push!(get!(() -> [Set{String}() for _ in months], firms, group)[at[month]], company)
        if status == "PV"; w = get!(() -> fill(Inf, length(months)), winner, group); w[at[month]] = min(w[at[month]], p); end
end
complete = sort([g for (g, w) in winner if all(isfinite, w)])
eligible = [g for g in complete if mean(length.(firms[g])) >= 2]
println(length(winner), " groups, ", length(complete), " with a winner in all ", length(months), " months, ", length(eligible), " of them with 2 or more companies on average")
chosen = sample_size >= length(eligible) ? eligible : sort(shuffle(MersenneTwister(1), eligible)[1:sample_size])

window_weights(T, k) = [i > T - min(k, T) ? 1 / min(k, T) : 0.0 for i in 1:T]
function smoothing_weights(T, target)

        target >= T && return fill(1 / T, T)
        weights(β) = (w = β .^ ((T - 1):-1:0); w ./ sum(w))
        low, high = 0.0, 1.0
        for _ in 1:60; mid = (low + high) / 2; effective_size(weights(mid)) < target ? (low = mid) : (high = mid); end

        return weights((low + high) / 2)
end
const largest = length(months)
const window_sizes = unique(round.(Int, exp.(range(log(2), log(largest), length = 11))))[1:(end - 1)]
const smoothing_sizes = exp.(range(log(1.5), log(0.95 * largest), length = 10))

# Price of highest weighted profit among the scenario prices, with ties going to the lower one.
function best_price(values, w, cost)

        order = sortperm(values)
        tail, best, x = sum(w), 0.0, Inf
        i = 1
        while i <= length(order)
                u, mass = values[order[i]], 0.0
                while i <= length(order) && values[order[i]] <= u * (1 + 1e-9); mass += w[order[i]]; i += 1; end
                if (u - cost) * tail > best + 1e-12; best, x = (u - cost) * tail, u; end
                tail -= mass
        end

        return x
end
earned(x, cost, nexts) = isfinite(x) ? mean(x <= ξ * (1 + 1e-9) ? x - cost : 0.0 for ξ in nexts) : 0.0

function weights_of(values)

        T = length(values)
        D = [abs(log(a) - log(b)) for a in values, b in values]
        nonzero = filter(>(1e-9), vec(D)); D ./= isempty(nonzero) ? 1.0 : median(nonzero)
        C = squared_costs(D)
        flat = isempty(nonzero)

        return ["SAA" => [fill(1 / T, T)], "SAA 2y" => [window_weights(T, 24)], "last" => [window_weights(T, 1)],
                "windowing" => [window_weights(T, k) for k in window_sizes],
                "smoothing" => [smoothing_weights(T, s) for s in smoothing_sizes],
                "WPF11" => [flat ? fill(1 / T, T) : wpf_weights(D, λ) for λ in penalties["WPF11"]],
                "WPF22" => [flat ? fill(1 / T, T) : wpf_weights(C, λ) for λ in penalties["WPF22"]]]
end

# Profits per decision, parameter, cost and hold, on raw prices and on prices rescaled by the
# highest price of the last 4 months.
function screen(series)

        decisions = (N + 1):length(series)
        out = Dict{String, Array{Float64, 4}}()
        regular = [maximum(series[max(1, t - 4):max(1, t - 1)]) for t in eachindex(series)]
        for (d, t) in enumerate(decisions)
                reference = median(series[(t - 24):(t - 1)])
                nexts = [series[t:min(t + H - 1, end)] for H in holds]
                raw, rescaled = series[1:(t - 1)], series[5:(t - 1)] ./ regular[5:(t - 1)] .* regular[t]
                for (suffix, values) in ["" => raw, " rescaled" => rescaled], (method, list) in weights_of(values)
                        if suffix != "" && method in ("SAA 2y", "last"); continue; end
                        P = get!(() -> zeros(length(decisions), length(list), length(costs), length(holds)), out, method * suffix)
                        for (k, w) in enumerate(list), (s, γ) in enumerate(costs)
                                x = best_price(values, w, γ * reference)
                                for h in eachindex(holds); P[d, k, s, h] = earned(x, γ * reference, nexts[h]) / reference; end
                        end
                end
                P = get!(() -> zeros(length(decisions), 1, length(costs), length(holds)), out, "clairvoyant")
                for (s, γ) in enumerate(costs), h in eachindex(holds); P[d, 1, s, h] = max(0.0, maximum(earned(x, γ * reference, nexts[h]) for x in nexts[h])) / reference; end
        end

        return out
end
results = Vector{Any}(undef, length(chosen))
started = time()
Threads.@threads :dynamic for i in eachindex(chosen); results[i] = screen(winner[chosen[i]]); end
serialize("temp/medicine-auctions/out/$label.jls", (; label, N, costs, holds, groups = chosen, series = [winner[g] for g in chosen], firms = [length.(firms[g]) for g in chosen], window_sizes, smoothing_sizes, penalties, results))
@printf("%s: %d groups, %.0f s, %d failed solves\n", label, length(chosen), time() - started, failed_weights[])
