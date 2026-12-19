using Serialization, Printf, Statistics

# Splits the products of a dump from pooled-general.jl into thirds by features of the price
# series and prints, for each third, the mean profit lost by smoothing and by WPF22 (% of the
# clairvoyant's profit) and the t statistic of their difference. Features use the whole series
# (all) or only the weeks before the first decision (early).
# COST selects the seller cost. julia features-split.jl DUMP.jls
γ = parse(Float64, get(ENV, "COST", "0.5"))
rows = [x for x in deserialize(ARGS[1])[γ] if x[3]["SAA all"] > 1e-9 && x[3]["clairvoyant"] > 1e-9]
function features(p)
        regular = [maximum(p[(t - 13):(t - 1)]) for t in 14:length(p)]
        q = p[14:end]
        deal = q .< 0.95 .* regular
        stay = sum(deal[1:(end - 1)] .& deal[2:end]) / max(1, sum(deal[1:(end - 1)]))
        depth = any(deal) ? median(1 .- q[deal] ./ regular[deal]) : 0.0
        steps = count(regular[2:end] .!= regular[1:(end - 1)]) / length(regular) * 52
        growth = (log(regular[end]) - log(regular[1])) / length(regular) * 52
        return (; share = mean(deal), stay, depth, steps, growth, distinct = Float64(length(unique(p))))
end
println(basename(ARGS[1]), ", seller cost ", γ, ": ", length(rows), " products")
for (span, cut) in [("all weeks", p -> p), ("weeks before the first decision", p -> p[1:117])]
        f = [features(cut(x[2])) for x in rows]
        println("  features from ", span)
        @printf("    %-34s %-22s %-22s %-22s\n", "feature (thirds: low, middle, high)", "smoothing / WPF22 (t)", "smoothing / WPF22 (t)", "smoothing / WPF22 (t)")
        for (label, key) in [("share of weeks on deal", :share), ("chance a deal week follows one", :stay), ("deal depth", :depth), ("regular price changes per year", :steps), ("regular price growth per year", :growth), ("distinct prices", :distinct)]
                v = [getfield(x, key) for x in f]
                order = sortperm(v); n = length(order); thirds = [order[1:(n ÷ 3)], order[(n ÷ 3 + 1):(2n ÷ 3)], order[(2n ÷ 3 + 1):n]]
                @printf("    %-34s", label)
                for third in thirds
                        a = [100 * rows[i][3]["smoothing"] / rows[i][3]["clairvoyant"] for i in third]; b = [100 * rows[i][3]["WPF22"] / rows[i][3]["clairvoyant"] for i in third]
                        d = b .- a
                        @printf(" %5.1f / %5.1f (%5.1f)  ", mean(a), mean(b), mean(d) / (std(d) / sqrt(length(d))))
                end
                @printf("  feature medians %.2f, %.2f, %.2f\n", [median(v[third]) for third in thirds]...)
        end
end
