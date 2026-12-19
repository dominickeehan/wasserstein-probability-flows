using Serialization, Printf, Statistics

# Report of screen-rival-price.jl. Regret is the clairvoyant's profit less the method's. A
# product's score is 100 × regret ÷ regret of SAA on every earlier price. Tuned is the single
# best parameter on every earlier decision of the product (SAA on the last N prices is one of the
# choices, ties go to the choice nearest to it), scored after the first 25 decisions. Hindsight is
# the best fixed parameter per product. Prints per file and over all files, per cost rule and
# cost share, the mean score over products, the score of the mean profit lost (regret as a share
# of the clairvoyant's profit, averaged over products, SAA all = 100) and paired t statistics.
# julia source/pricing/report-rival-price.jl FILE...
include("report-functions.jl")

function table(rows, title)
        rows = [r for r in rows if r["SAA all"] > 1e-9 && r["clairvoyant"] > 1e-9]
        if isempty(rows); return; end
        ratio(m) = [100 * r[m] / r["SAA all"] for r in rows]
        lost(m) = mean(r[m] / r["clairvoyant"] for r in rows)
        @printf("  %s, %d products, SAA all loses %.1f%% of the clairvoyant's profit\n", title, length(rows), 100 * lost("SAA all"))
        @printf("    %-18s", ""); for m in columns; @printf(" %8s", short[m]); end; println()
        @printf("    %-18s", "mean score"); for m in columns; @printf(" %8.1f", mean(ratio(m))); end; println()
        @printf("    %-18s", "median score"); for m in columns; @printf(" %8.1f", median(ratio(m))); end; println()
        @printf("    %-18s", "mean profit lost"); for m in columns; @printf(" %8.1f", 100 * lost(m) / lost("SAA all")); end; println()
        @printf("    %-18s %8s %8s %8s", "hindsight, mean", "", "", ""); for m in methods; @printf(" %8.1f", mean(ratio(m * " hindsight"))); end; println()
        rivals = ["last", "regular", "SAA", "windowing", "smoothing", "SAA all rescaled", "SAA rescaled", "windowing rescaled", "smoothing rescaled"]
        for w in ["WPF11", "WPF22", "WPF11 rescaled", "WPF22 rescaled"]
                wins = count(r -> r[w] < min(r["SAA all"], minimum(r[b] for b in rivals)) - 1e-9, rows)
                @printf("    %-15s below every other method in %3d of %d; t against", w, wins, length(rows))
                for b in rivals
                        d = [(r[w] - r[b]) / r["clairvoyant"] for r in rows]
                        @printf(" %s %.1f", short[b], std(d) > 0 ? mean(d) / (std(d) / sqrt(length(d))) : 0.0)
                end
                println()
        end
end

everything = Dict{Tuple{Int, Int, Int}, Vector{Dict{String, Float64}}}()
horizons = Int[]
only_horizon = parse(Int, get(ENV, "HORIZON", "0"))
cases = Tuple{String, Float64}[]
only_rule = parse(Int, get(ENV, "RULE", "0"))
for file in ARGS
        r = deserialize(file)
        global cases = r.cases
        global horizons = r.horizons
        println("\n", r.label, ", last ", r.N, " prices, decisions every ", r.spacing, " weeks, ", length(r.results), " products")
        far = Dict(m => mean(hcat([v.sizes[m] for v in values(r.results)]...), dims = 2) for m in ["windowing", "smoothing", "WPF11", "WPF22"])
        for m in ["windowing", "smoothing", "WPF11", "WPF22"]; println("  distance from equal weights by parameter (total variation, %), ", m, ": ", join(round.(Int, 100 .* vec(far[m])), " ")); end
        for (h, H) in enumerate(r.horizons), rule in 1:2, s in eachindex(r.cases)
                if (only_rule > 0 && rule != only_rule) || (only_horizon > 0 && H != only_horizon); continue; end
                rows = [scores(v.out, s, rule, h, cld(H, r.spacing)) for v in values(r.results)]
                append!(get!(everything, (rule, s, h), Dict{String, Float64}[]), rows)
                if length(ARGS) == 1 || haskey(ENV, "EACH"); table(rows, @sprintf("%d weeks, %s %s %.2f (%s)", H, r.cases[s][1], r.cases[s][1] == "seller" ? "cost" : "value", r.cases[s][2], rules[rule])); end
        end
end
if length(ARGS) > 1
        println("\nall files together")
        for (h, H) in enumerate(horizons), rule in 1:2, s in eachindex(cases)
                if (only_rule > 0 && rule != only_rule) || (only_horizon > 0 && H != only_horizon); continue; end
                table(everything[(rule, s, h)], @sprintf("%d weeks, %s %s %.2f (%s)", H, cases[s][1], cases[s][1] == "seller" ? "cost" : "value", cases[s][2], rules[rule]))
        end
end
