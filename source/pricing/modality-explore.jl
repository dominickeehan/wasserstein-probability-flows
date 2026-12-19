using Serialization, Printf, Statistics

# Exploration: WPF11's gain over smoothing by several candidate measures of how many price levels
# a product has at one time. From the first 117 weeks (all weeks if fewer), cut into windows of
# WINDOW weeks (default 26):
#       distinct:   distinct prices in the 117 weeks.
#       concurrent: mean number of distinct prices per window.
#       effective:  mean over windows of exp(entropy of the shares of weeks at each price).
#       changes:    price changes per year.
# julia modality-explore.jl LABEL=DUMP...
γ = parse(Float64, get(ENV, "COST", "0.5"))
window = parse(Int, get(ENV, "WINDOW", "26"))

function describe(prices)
        p = prices[1:min(117, end)]
        blocks = [p[i:(i + window - 1)] for i in 1:window:(length(p) - window + 1)]
        effective(b) = exp(-sum(q * log(q) for q in [count(==(v), b) / length(b) for v in unique(b)]))
        return (distinct = Float64(length(unique(p))), concurrent = mean(length(unique(b)) for b in blocks), effective = mean(effective(b) for b in blocks),
                changes = 52 * count(t -> p[t] != p[t - 1], 2:length(p)) / length(p))
end

all_rows = []
for arg in ARGS
        label, file = split(arg, "=")
        append!(all_rows, [(label, describe(x[2]), x[3]) for x in deserialize(file)[γ] if x[3]["SAA all"] > 1e-9 && x[3]["clairvoyant"] > 1e-9])
end
labels = unique(first.(all_rows))
bins = Dict(:distinct => [0, 2, 3, 4, 6, 9, 1000], :concurrent => [0, 1.25, 1.75, 2.25, 3, 4, 1000], :effective => [0, 1.1, 1.3, 1.6, 2.0, 2.5, 1000], :changes => [-1, 2, 5, 10, 15, 25, 1000])
for measure in (:distinct, :concurrent, :effective, :changes)
        edges = bins[measure]
        println("\n$measure: medians ", join(["$l $(round(median(getproperty(r[2], measure) for r in all_rows if r[1] == l), digits = 2))" for l in labels], ", "))
        @printf("  %-13s", ""); for b in 1:(length(edges) - 1); @printf(" %27s", "$(edges[b]) to $(edges[b + 1])"); end; println()
        for label in [labels; "all"]
                @printf("  %-13s", label)
                for b in 1:(length(edges) - 1)
                        rows = [r for r in all_rows if (label == "all" || r[1] == label) && edges[b] < getproperty(r[2], measure) <= edges[b + 1]]
                        if length(rows) < 8; @printf(" %27s", length(rows) == 0 ? "" : "($(length(rows)))"); continue; end
                        a = [100 * r[3]["smoothing"] / r[3]["clairvoyant"] for r in rows]; w = [100 * r[3]["WPF11"] / r[3]["clairvoyant"] for r in rows]
                        d = w .- a
                        @printf(" %6.1f /%5.1f (%5.1f, %4d)", mean(a), mean(w), mean(d) / (std(d) / sqrt(length(d))), length(rows))
                end
                println()
        end
end
