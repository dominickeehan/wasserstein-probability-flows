using Serialization, Printf, Statistics

# Splits the products of dumps from pooled-general.jl by the number of distinct prices in the
# 117 weeks before the first decision and prints, per bin and data set, the mean profit lost by
# smoothing and by WPF11 (% of the clairvoyant's profit) and the t statistic of the difference.
# COST selects the seller cost. julia levels-split.jl LABEL=DUMP...
γ = parse(Float64, get(ENV, "COST", "0.5"))
edges = [0, 2, 3, 4, 6, 9, 1000]
all_rows = []
for arg in ARGS
        label, file = split(arg, "=")
        rows = [(label, length(unique(x[2][1:117])), x[3]) for x in deserialize(file)[γ] if x[3]["SAA all"] > 1e-9 && x[3]["clairvoyant"] > 1e-9]
        append!(all_rows, rows)
end
println("seller cost ", γ, ": profit lost, % of the clairvoyant's profit, smoothing / WPF11 (t of the difference, products), by distinct prices in the first 117 weeks")
@printf("  %-10s", ""); for b in 1:(length(edges) - 1); @printf(" %26s", edges[b + 1] > 100 ? "$(edges[b] + 1) or more" : edges[b] + 1 == edges[b + 1] ? "$(edges[b + 1])" : "$(edges[b] + 1) to $(edges[b + 1])"); end; println()
for label in [unique(first.(all_rows)); "all"]
        @printf("  %-10s", label)
        for b in 1:(length(edges) - 1)
                rows = [r for r in all_rows if (label == "all" || r[1] == label) && edges[b] < r[2] <= edges[b + 1]]
                if length(rows) < 8; @printf(" %26s", length(rows) == 0 ? "" : "($(length(rows)))"); continue; end
                a = [100 * r[3]["smoothing"] / r[3]["clairvoyant"] for r in rows]; w = [100 * r[3]["WPF11"] / r[3]["clairvoyant"] for r in rows]
                d = w .- a
                @printf(" %6.1f /%5.1f (%5.1f, %3d)", mean(a), mean(w), mean(d) / (std(d) / sqrt(length(d))), length(rows))
        end
        println()
end
