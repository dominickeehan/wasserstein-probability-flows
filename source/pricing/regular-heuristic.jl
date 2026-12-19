using Serialization, Printf, Statistics
include("report-functions.jl")

# Scores of the rule "price at the lowest of the offers' highest prices of the last L weeks" on
# the output of screen-two-rivals.jl, next to the shared-tuning scores of a dump from
# pooled-general.jl made on the same files (SAA all = 100, mean over products).
# julia regular-heuristic.jl DUMP.jls FILE...
dump = deserialize(ARGS[1])
runs = [deserialize(f) for f in ARGS[2:end]]
H = 13
looks = [1, 2, 3, 4, 6, 8, 13, 26]
@printf("%-13s", "seller cost"); for L in looks; @printf(" %7s", "L=$L"); end
for m in ["smooth", "smooth-r", "WPF11", "WPF22", "WPF11-r", "WPF22-r"]; @printf(" %8s", m); end; println("   t of L=4 rule against WPF11, WPF22, WPF22-r (negative: rule better)")
for γ in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
        rows = Dict(name => row for (name, series, row) in dump[γ])
        scores = [Float64[] for _ in looks]; shares = Dict{String, Vector{Float64}}()
        for r in runs, (name, v) in r.results
                row = rows[name]
                if !(row["SAA all"] > 1e-9 && row["clairvoyant"] > 1e-9); continue; end
                c = γ * median(v.series[1:r.N])
                scored = v.decisions[(warm + 1):end]
                for (i, L) in enumerate(looks)
                        profit = 0.0
                        for t in scored
                                offers = hasproperty(v, :both) ? v.both : reshape(v.series, :, 1)
                                x = minimum(maximum(offers[(t - L):(t - 1), k]) for k in 1:size(offers, 2))
                                profit += mean((x - c) * (x <= ξ) for ξ in v.series[t:(t + H - 1)])
                        end
                        push!(scores[i], row["clairvoyant"] - profit)
                        push!(get!(shares, "L=$L", Float64[]), (row["clairvoyant"] - profit) / row["clairvoyant"])
                end
                for m in ["smoothing", "smoothing rescaled", "WPF11", "WPF22", "WPF11 rescaled", "WPF22 rescaled", "SAA all"]; push!(get!(shares, m, Float64[]), row[m] / row["clairvoyant"]); end
                push!(get!(shares, "base", Float64[]), row["SAA all"])
        end
        @printf("%-13.2f", γ)
        for i in eachindex(looks); @printf(" %7.1f", mean(100 .* scores[i] ./ shares["base"])); end
        for m in ["smoothing", "smoothing rescaled", "WPF11", "WPF22", "WPF11 rescaled", "WPF22 rescaled"]; @printf(" %8.1f", mean(100 .* shares[m] ./ shares["SAA all"])); end
        t(a, b) = (d = shares[a] .- shares[b]; mean(d) / (std(d) / sqrt(length(d))))
        @printf("   %.1f, %.1f, %.1f (%d products)\n", t("L=4", "WPF11"), t("L=4", "WPF22"), t("L=4", "WPF22 rescaled"), length(shares["base"]))
end
