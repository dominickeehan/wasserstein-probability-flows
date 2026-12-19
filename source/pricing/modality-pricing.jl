using Serialization, Printf, Statistics

# Relates WPF11's gain over smoothing to how many price levels a product returns to. From the
# prices of the first 117 weeks of a product (all of them if it has fewer):
#       levels:     distinct prices.
#       recurring:  distinct prices held in two or more separate spells (a spell is a run of
#                   consecutive weeks at one price).
#       share:      share of weeks at a recurring price.
# Prints per data set the quartiles of these, then the profit lost by smoothing and by WPF11 (% of
# the clairvoyant's profit) and the t statistic of the difference across products, by the number
# of recurring prices. Reads the dumps of pooled-general.jl. COST selects the seller cost.
# julia modality-pricing.jl LABEL=DUMP...
γ = parse(Float64, get(ENV, "COST", "0.5"))

function describe(prices)
        p = prices[1:min(117, end)]
        starts = [t for t in eachindex(p) if t == 1 || p[t] != p[t - 1]]
        spells = Dict{Float64, Int}()
        for t in starts; spells[p[t]] = get(spells, p[t], 0) + 1; end
        recurring = [price for (price, n) in spells if n >= 2]
        return (levels = length(spells), recurring = length(recurring), share = mean(in(recurring), p))
end

edges = [-1, 0, 1, 2, 3, 5, 8, 1000]
all_rows = []
for arg in ARGS
        label, file = split(arg, "=")
        append!(all_rows, [(label, describe(x[2]), x[3]) for x in deserialize(file)[γ] if x[3]["SAA all"] > 1e-9 && x[3]["clairvoyant"] > 1e-9])
end
labels = unique(first.(all_rows))
println("first 117 weeks of each product: quartiles of distinct prices | prices held in two or more spells | share of weeks at such a price")
for label in labels
        rows = [r[2] for r in all_rows if r[1] == label]
        q(f) = quantile([Float64(f(r)) for r in rows], [0.25, 0.5, 0.75])
        @printf("  %-12s %5d products | %4.1f %4.1f %4.1f | %4.1f %4.1f %4.1f | %4.2f %4.2f %4.2f\n", label, length(rows), q(r -> r.levels)..., q(r -> r.recurring)..., q(r -> r.share)...)
end
name(b) = edges[b + 1] > 100 ? "$(edges[b] + 1) or more" : edges[b] + 1 == edges[b + 1] ? "$(edges[b + 1])" : "$(edges[b] + 1) to $(edges[b + 1])"
println("\nseller cost $γ: profit lost, % of the clairvoyant's profit, smoothing / WPF11 (t of the difference, products), by the number of prices held in two or more spells")
@printf("  %-12s", ""); for b in 1:(length(edges) - 1); @printf(" %27s", name(b)); end; println()
for label in [labels; "all"]
        @printf("  %-12s", label)
        for b in 1:(length(edges) - 1)
                rows = [r for r in all_rows if (label == "all" || r[1] == label) && edges[b] < r[2].recurring <= edges[b + 1]]
                if length(rows) < 8; @printf(" %27s", length(rows) == 0 ? "" : "($(length(rows)))"); continue; end
                a = [100 * r[3]["smoothing"] / r[3]["clairvoyant"] for r in rows]; w = [100 * r[3]["WPF11"] / r[3]["clairvoyant"] for r in rows]
                d = w .- a
                @printf(" %6.1f /%5.1f (%5.1f, %4d)", mean(a), mean(w), mean(d) / (std(d) / sqrt(length(d))), length(rows))
        end
        println()
end
