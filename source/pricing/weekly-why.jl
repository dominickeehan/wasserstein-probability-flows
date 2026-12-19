using Serialization, Printf, Statistics

# Explains the weekly test. Per product and chain, features of the rival's prices over the scored
# weeks and the profit lost by WPF11 minus smoothing (% of the profit of a seller who knows next
# week's price), tuned as in weekly-score.jl. Splits the difference by what the price did that week.
#       changes:  share of weeks with a new price.
#       returns:  share of the changes that go to a price seen in the 52 weeks before.
#       levels:   distinct prices in the last 52 weeks, averaged over the weeks.
#       spread:   standard deviation of the log price over those 52 weeks.
#       stay low / stay high: chance that a price below / at the 52-week high keeps its side next week.
#       new highs: changes of the 8-week high per year.
# Saves one row per product to temp/bidding/out/weekly-why.jls.
const warm = 26
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
A, B, H, C, S = "temp/austria-prices/", "temp/australia-prices/", "temp/hong-kong-prices/", "temp/canada-prices/", "temp/purchase-timing/data-store/"
files = Dict("coles" => [B * "prices-coles.jls"], "woolworths" => [B * "prices-woolworths.jls"], "slovenia" => [A * "prices-short-sparSi.jls"], "hofer" => [A * "prices-short-hofer.jls"],
             "billa" => [A * "prices-billa-$x.jls" for x in ["aa", "ab", "ac", "2aa", "2ab", "2ac"]], "spar" => [A * "prices-spar-$x.jls" for x in ["oaa", "oab", "oac", "2oaa", "2oab", "2oac"]],
             "dominicks" => [S * "prices-store-$x.jls" for x in ["ber", "bjc", "cer", "cig", "frj", "lnd", "oat"]])
for c in ["watsons", "aeon", "parknshop", "jasons"]; files[c] = [H * "prices-$c.jls"]; end
for c in ["loblaws", "nofrills", "metro", "walmart", "saveonfoods", "voila", "tandt", "galleria"]; files[c] = [C * "prices-$c.jls"]; end
kinds = ["same price", "back to a price of the last 52 weeks", "new price"]
rows = NamedTuple[]
for (chain, paths) in files
        path = isfile("temp/bidding/out/weekly-all-$chain.jls") ? "temp/bidding/out/weekly-all-$chain.jls" : "temp/bidding/out/weekly-$chain.jls"
        r = deserialize(path); prices = Dict(p for f in paths for p in deserialize(f)); longest = maximum(x.length for x in r.results)
        at(x, d) = longest - x.length + x.weeks[d]
        first_week = minimum(at(x, 1) for x in r.results)
        for (s, cost) in enumerate(r.costs)
                picked = Dict{String, Vector{Vector{Float64}}}()
                for m in ["smoothing", "WPF11", "last"]
                        P = [m == "last" ? x.out[m][:, :, s] : hcat(x.out[m][:, :, s], x.out["SAA"][:, 1, s]) for x in r.results]; K = size(P[1], 2)
                        total = zeros(longest, K); for (x, p) in zip(r.results, P), d in eachindex(x.weeks); total[at(x, d), :] .+= p[d, :]; end
                        past = cumsum(total, dims = 1); pick = [w <= first_week ? K : last_best(past[w - 1, :]) for w in 1:longest]
                        picked[m] = [[p[d, pick[at(x, d)]] for d in eachindex(x.weeks)] for (x, p) in zip(r.results, P)]
                end
                for (i, x) in enumerate(r.results)
                        v = prices[r.names[i]]; @assert length(v) == x.length
                        D = [d for d in eachindex(x.weeks) if at(x, d) >= first_week + warm]; T = x.weeks[D]; best = sum(x.out["clairvoyant"][D, 1, s]); best <= 1e-9 && continue
                        before(t) = v[max(1, t - 52):(t - 1)]; kind(t) = v[t] == v[t - 1] ? 1 : v[t] in before(t) ? 2 : 3; k = kind.(T)
                        diffs = 100 .* (picked["smoothing"][i][D] .- picked["WPF11"][i][D]) ./ best
                        high(t) = v[t - 1] >= maximum(before(t)) * 0.98; stays(t) = (v[t] >= maximum(before(t)) * 0.98) == high(t)
                        share(f, G) = isempty(G) ? NaN : mean(f.(G)); eights = [maximum(v[max(1, t - 7):t]) for t in T]
                        saa = 100 * (best - sum(x.out["SAA all"][D, 1, s])) / best
                        push!(rows, (; chain, cost, name = r.names[i], difference = sum(diffs), bykind = [sum(diffs[k .== j]) for j in 1:3], kindshare = [mean(k .== j) for j in 1:3], saa,
                                     smoothing = 100 * (best - sum(picked["smoothing"][i][D])) / best, WPF11 = 100 * (best - sum(picked["WPF11"][i][D])) / best, last = 100 * (best - sum(picked["last"][i][D])) / best,
                                     changes = mean(k .> 1), returns = count(k .> 1) == 0 ? NaN : count(k .== 2) / count(k .> 1), levels = mean(length(unique(before(t))) for t in T), spread = mean(std(log.(before(t))) for t in T),
                                     staylow = share(stays, filter(!high, T)), stayhigh = share(stays, filter(high, T)), low = mean(.!high.(T)), highs = 52 * mean(abs.(diff(eights)) .> 1e-9)))
                end
        end
end
serialize("temp/bidding/out/weekly-why.jls", rows)
skip(v) = filter(isfinite, v)
for cost in (0.5,)
        chains = sort(unique(r.chain for r in rows), by = c -> mean(r.difference for r in rows if r.chain == c && r.cost == cost))
        @printf("cost %.1f, WPF11 minus smoothing in %% of the best profit (negative = WPF11 better)\n%-12s %6s | %6s %6s %6s | %7s %7s %6s %6s %7s %8s %6s %6s | %s\n", cost, "chain", "diff", "same", "back", "new", "changes", "returns", "levels", "spread", "staylow", "stayhigh", "low", "highs", "last/SAA")
        for c in chains
                R = [r for r in rows if r.chain == c && r.cost == cost]; f(g) = mean(skip([g(r) for r in R]))
                @printf("%-12s %6.2f | %6.2f %6.2f %6.2f | %7.2f %7.2f %6.1f %6.3f %7.2f %8.2f %6.2f %6.1f | %.2f\n", c, f(r -> r.difference), f(r -> r.bykind[1]), f(r -> r.bykind[2]), f(r -> r.bykind[3]), f(r -> r.changes), f(r -> r.returns), f(r -> r.levels), f(r -> r.spread), f(r -> r.staylow), f(r -> r.stayhigh), f(r -> r.low), f(r -> r.highs), mean(r.last for r in R) / mean(r.saa for r in R))
        end
end
