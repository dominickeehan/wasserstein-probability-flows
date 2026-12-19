using Serialization, Printf, Statistics

# Scores of weekly-roll.jl runs. One parameter per method for all products of a chain, the single
# best on the weeks already seen (ties to the choice nearest equal weights, the last of each grid).
# The first WARM weeks are only used for tuning. Score = profit lost against a seller who knows
# next week's price, as a share of that seller's profit, averaged over products, equal weights on
# every earlier price = 100. t over products, and over weeks (Newey-West with 13 lags).
# julia weekly-score.jl FILE...
warm = parse(Int, get(ENV, "WARM", "26"))
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
newey(d, L) = (n = length(d); m = mean(d); e = d .- m; g(l) = sum(e[(l + 1):n] .* e[1:(n - l)]) / n; m / sqrt(max((g(0) + 2 * sum((1 - l / (L + 1)) * g(l) for l in 1:min(L, n - 1))) / n, 1e-300)))
every = ["last", "windowing", "smoothing", "WPF11", "WPF22"]
@printf("%-12s %4s %8s %9s | %6s %6s %6s %6s %6s %6s | best in hindsight %5s %5s %5s | t over products / weeks: WPF11-smo, WPF22-smo, WPF11-last, WPF22-last, smo-last\n", "chain", "cost", "products", "weeks", "SAA", "last", "window", "smooth", "WPF11", "WPF22", "smo", "WPF11", "WPF22")
for f in ARGS
        r = deserialize(f); methods = filter(m -> haskey(r.results[1].out, m), every); longest = maximum(x.length for x in r.results)
        for (s, γ) in enumerate(r.costs)
                at(x, d) = longest - x.length + x.weeks[d]                 # Calendar week, as every series ends in the same week.
                first_week = minimum(at(x, 1) for x in r.results); W = longest
                scored(x) = [d for d in eachindex(x.weeks) if at(x, d) >= first_week + warm]
                lost = Dict{String, Vector{Float64}}(); byweek = Dict{String, Vector{Float64}}(); hind = Dict{String, Float64}()
                best = [sum(x.out["clairvoyant"][scored(x), 1, s]) for x in r.results]
                base = best .- [sum(x.out["SAA all"][scored(x), 1, s]) for x in r.results]
                keep = findall(i -> base[i] > 1e-9 && best[i] > 1e-9, eachindex(best))
                score(l) = 100 * mean(l[i] / best[i] for i in keep) / mean(base[i] / best[i] for i in keep)
                for m in methods
                        P = [m == "last" ? x.out[m][:, :, s] : hcat(x.out[m][:, :, s], x.out["SAA"][:, 1, s]) for x in r.results]; K = size(P[1], 2)
                        total = zeros(W, K); for (x, p) in zip(r.results, P), d in eachindex(x.weeks); total[at(x, d), :] .+= p[d, :]; end
                        past = cumsum(total, dims = 1)
                        pick = [w <= first_week ? K : last_best(past[w - 1, :]) for w in 1:W]
                        lost[m] = [best[i] - sum(P[i][d, pick[at(x, d)]] for d in scored(x); init = 0.0) for (i, x) in enumerate(r.results)]
                        week = zeros(W); for i in keep, d in scored(r.results[i]); x = r.results[i]; week[at(x, d)] += (x.out["clairvoyant"][d, 1, s] - P[i][d, pick[at(x, d)]]) / best[i]; end
                        byweek[m] = week[(first_week + warm):W]
                        hind[m] = minimum(score([best[i] - sum(P[i][scored(x), k]) for (i, x) in enumerate(r.results)]) for k in 1:K)
                end
                t(a, b) = !haskey(lost, a) ? "-" : (d = [(lost[a][i] - lost[b][i]) / best[i] for i in keep]; @sprintf("%.1f/%.1f", mean(d) / (std(d) / sqrt(length(d))), newey(byweek[a] .- byweek[b], 13)))
                counts = [length(scored(x)) for x in r.results[keep]]
                @printf("%-12s %4.1f %8d %4d-%-4d | %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f | %5.1f %5.1f %5.1f | %s  %s  %s  %s  %s\n", r.name, γ, length(keep), extrema(counts)..., 100.0, score(lost["last"]), score(lost["windowing"]), score(lost["smoothing"]), score(lost["WPF11"]), haskey(lost, "WPF22") ? score(lost["WPF22"]) : NaN, hind["smoothing"], hind["WPF11"], get(hind, "WPF22", NaN),
                        t("WPF11", "smoothing"), t("WPF22", "smoothing"), t("WPF11", "last"), t("WPF22", "last"), t("smoothing", "last"))
        end
end
