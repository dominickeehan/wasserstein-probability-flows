using Serialization, Printf, Statistics
include("report-functions.jl")

# Relates the gap between smoothing and WPF22 (regret as a share of the clairvoyant's profit,
# price held 13 weeks, fixed reference) to features of each product's price series.
# julia source/pricing/features.jl FILE...
for file in ARGS
        r = deserialize(file)
        h = findfirst(==(13), r.horizons)
        lag = cld(13, r.spacing)
        println("\n", r.label)
        for s in findall(c -> c[1] == "seller" && c[2] in (0.0, 0.5, 0.7), r.cases)
                names = collect(keys(r.results))
                rows = [scores(r.results[n].out, s, 1, h, lag) for n in names]
                keep = [i for i in eachindex(rows) if rows[i]["SAA all"] > 1e-9]
                gap = [(rows[i]["smoothing"] - min(rows[i]["WPF11"], rows[i]["WPF22"])) / rows[i]["clairvoyant"] for i in keep]
                gap22 = [(rows[i]["smoothing"] - rows[i]["WPF22"]) / rows[i]["clairvoyant"] for i in keep]
                features = Dict{String, Vector{Float64}}()
                for i in keep
                        p = r.results[names[i]].series
                        regular = [t > 13 ? maximum(p[(t - 13):(t - 1)]) : p[1] for t in eachindex(p)]
                        deal = [t > 13 && p[t] < 0.95 * regular[t] for t in eachindex(p)]
                        push!(get!(features, "deal share", Float64[]), mean(deal))
                        push!(get!(features, "deal persistence", Float64[]), std(deal) > 0 ? cor(deal[1:(end - 1)], deal[2:end]) : 0.0)
                        push!(get!(features, "distinct prices", Float64[]), length(unique(p)))
                        push!(get!(features, "price changes per year", Float64[]), 52 * mean(p[2:end] .!= p[1:(end - 1)]))
                        push!(get!(features, "regular price changes per year", Float64[]), 52 * mean(regular[15:end] .!= regular[14:(end - 1)]))
                        push!(get!(features, "regular price growth", Float64[]), regular[end] / regular[14])
                        push!(get!(features, "median deal depth", Float64[]), any(deal) ? median(1 .- p[deal] ./ regular[deal]) : 0.0)
                end
                @printf("  seller cost %.1f: smoothing less WPF22, mean %.3f, positive in %d of %d; correlations with", r.cases[s][2], mean(gap22), count(>(1e-9), gap22), length(gap22))
                for f in sort(collect(keys(features))); @printf(" %s %+.2f;", f, cor(features[f], gap22)); end
                println()
                order = sortperm(features["deal share"])
                third = div(length(order), 3)
                @printf("    by deal share thirds (low, mid, high): gap %.3f %.3f %.3f; deal share %.2f %.2f %.2f\n", mean(gap22[order[1:third]]), mean(gap22[order[(third + 1):(2 * third)]]), mean(gap22[order[(2 * third + 1):end]]), mean(features["deal share"][order[1:third]]), mean(features["deal share"][order[(third + 1):(2 * third)]]), mean(features["deal share"][order[(2 * third + 1):end]]))
        end
end
