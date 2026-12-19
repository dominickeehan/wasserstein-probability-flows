using Serialization, Printf, Statistics
include("report-functions.jl")

# Checks the tuning of one saved pricing run (files of screen-rival-price.jl). Per cost it prints
# the score of every fixed parameter on the scored decisions (the curve), the best of them in
# hindsight, and the tuned score when the parameter is the single best on past finished decisions
# over all, the last 52 and the last 26 weeks. Score = mean over products of profit lost as a
# share of the clairvoyant's profit, SAA on every earlier price = 100.
# WARM and HORIZON as in pooled-general.jl. julia tuning-check.jl NAME FILE...
H = parse(Int, get(ENV, "HORIZON", "13")); warm = parse(Int, get(ENV, "WARM", "25"))
costs = parse.(Float64, split(get(ENV, "COSTS", "0.3,0.5,0.7"), ","))
runs = [deserialize(f) for f in ARGS[2:end]]
r1 = runs[1]; h = findfirst(==(H), r1.horizons)
products = [(v, r.N) for r in runs for v in values(r.results) if length(v.decisions) > warm]
longest = maximum(length(v.series) for (v, N) in products)
println("== ", ARGS[1], ": ", length(products), " products, scored decisions per product ", extrema(length(v.decisions) - warm for (v, N) in products))
println("   smoothing sizes ", round.(r1.smoothing_sizes, digits = 1), "\n   WPF11 λ ", round.(r1.penalties["WPF11"], sigdigits = 2), "\n   WPF22 λ ", round.(r1.penalties["WPF22"], sigdigits = 2))
for cost in costs
        s = findfirst(==(("seller", cost)), r1.cases)
        clair = [sum(v.out["clairvoyant"][(warm + 1):end, 1, s, 1, h]) for (v, N) in products]
        saa = [c - sum(v.out["SAA all"][(warm + 1):end, 1, s, 1, h]) for (c, (v, N)) in zip(clair, products)]
        keep = findall(i -> saa[i] > 1e-9 && clair[i] > 1e-9, eachindex(clair))
        base = mean(saa[i] / clair[i] for i in keep)
        score(lost) = 100 * mean(lost[i] / clair[i] for i in keep) / base
        for m in ["smoothing", "WPF11", "WPF22"]
                P = [hcat(v.out[m][:, :, s, 1, h], v.out["SAA"][:, 1, s, 1, h]) for (v, N) in products]
                K = size(P[1], 2)
                curve = [score([clair[i] - sum(P[i][(warm + 1):end, k]) for i in eachindex(P)]) for k in 1:K]
                known = Dict{Int, Vector{Float64}}()
                for (i, (v, N)) in enumerate(products), (d, t) in enumerate(v.decisions)
                        c = longest - length(v.series) + t + H - 1
                        known[c] = get(known, c, zeros(K)) .+ P[i][d, :] ./ median(v.series[1:N])
                end
                tuned = Dict{Int, Float64}(); picks = Dict{Int, Vector{Int}}()
                for tune in (100000, 52, 26)
                        pick(c) = (w = [known[x] for x in keys(known) if c - tune <= x < c]; isempty(w) ? K : last_best(round.(sum(w), digits = 9)))
                        at = Dict(c => pick(c) for c in unique(longest - length(v.series) + t for (v, N) in products for t in v.decisions))
                        tuned[tune] = score([clair[i] - sum(P[i][d, at[longest - length(v.series) + v.decisions[d]]] for d in (warm + 1):length(v.decisions)) for (i, (v, N)) in enumerate(products)])
                        scored = sort(unique(longest - length(v.series) + v.decisions[d] for (v, N) in products for d in (warm + 1):length(v.decisions)))
                        picks[tune] = [at[c] for c in scored]
                end
                counts = [count(==(k), picks[100000]) for k in 1:K]
                @printf("  cost %.1f %-9s curve %s | hindsight %5.1f (no. %d) | tuned all %5.1f, 52w %5.1f, 26w %5.1f | picks %s\n", cost, m, join([@sprintf("%5.1f", c) for c in curve], " "), minimum(curve), argmin(curve), tuned[100000], tuned[52], tuned[26], join(counts, " "))
        end
end
