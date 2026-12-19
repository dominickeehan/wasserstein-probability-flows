using Serialization, Printf, Statistics
# Scores of the weekly test with the parameter chosen on the last 13, 26 or 52 weeks or on every
# earlier week, otherwise as weekly-score.jl (one parameter per method and chain, first 26 weeks
# unscored, equal weights on every earlier price = 100, t of WPF11 minus smoothing over products).
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
chains = ["coles", "woolworths", "metro", "billa", "loblaws", "voila", "dominicks", "hofer", "nofrills", "saveonfoods", "aeon", "tandt", "slovenia", "walmart", "spar", "watsons", "jasons", "galleria", "parknshop"]
lengths = [13, 26, 52, 10^6]
lines = Dict(c => String[] for c in (0.3, 0.5, 0.7)); tally = Dict{Tuple{Float64, Int}, Vector{Int}}(); means = Dict{Tuple{Float64, Int, String}, Vector{Float64}}()
for c in chains
        f = "temp/bidding/out/weekly-all-$c.jls"; r = deserialize(isfile(f) ? f : "temp/bidding/out/weekly-$c.jls"); W = maximum(x.length for x in r.results)
        at(x, d) = W - x.length + x.weeks[d]; first_week = minimum(at(x, 1) for x in r.results)
        S = [[d for d in eachindex(x.weeks) if at(x, d) >= first_week + 26] for x in r.results]
        for (s, cost) in enumerate(r.costs)
                best = [sum(x.out["clairvoyant"][D, 1, s]) for (x, D) in zip(r.results, S)]; base = best .- [sum(x.out["SAA all"][D, 1, s]) for (x, D) in zip(r.results, S)]
                keep = findall(i -> base[i] > 1e-9 && best[i] > 1e-9, eachindex(best)); cells = String[]; lost = Dict{Tuple{String, Int}, Vector{Float64}}()
                for m in ["smoothing", "WPF11", "WPF22"]
                        haskey(r.results[1].out, m) || continue
                        P = [hcat(x.out[m][:, :, s], x.out["SAA"][:, 1, s]) for x in r.results]; K = size(P[1], 2)
                        total = zeros(W, K); for (x, p) in zip(r.results, P), d in eachindex(x.weeks); total[at(x, d), :] .+= p[d, :]; end; past = cumsum(total, dims = 1)
                        for L in lengths
                                pick = [w <= first_week ? K : last_best(past[w - 1, :] .- (w - 1 - L >= 1 ? past[w - 1 - L, :] : zeros(K))) for w in 1:W]
                                lost[(m, L)] = [(best[i] - sum(P[i][d, pick[at(x, d)]] for d in S[i]; init = 0.0)) / best[i] for (i, x) in enumerate(r.results)][keep]
                        end
                end
                b = mean(base[i] / best[i] for i in keep)
                for L in lengths
                        d = lost[("WPF11", L)] .- lost[("smoothing", L)]; t = mean(d) / (std(d) / sqrt(length(d)))
                        push!(cells, @sprintf("%5.1f /%5.1f (%4.1f)", 100 * mean(lost[("smoothing", L)]) / b, 100 * mean(lost[("WPF11", L)]) / b, t))
                        v = get!(tally, (cost, L), [0, 0, 0]); v[t <= -2 ? 1 : t >= 2 ? 3 : 2] += 1
                        for m in ["smoothing", "WPF11"]; push!(get!(means, (cost, L, m), Float64[]), 100 * mean(lost[(m, L)]) / b); end
                end
                push!(lines[cost], @sprintf("%-12s | %s", c, join(cells, " | ")))
        end
end
for cost in (0.5, 0.3, 0.7)
        println("\ncost $cost: smoothing / WPF11 (t), tuned on the last 13, 26, 52 weeks, all earlier weeks"); foreach(println, lines[cost])
        println("mean over chains | ", join([@sprintf("%5.1f /%5.1f", mean(means[(cost, L, "smoothing")]), mean(means[(cost, L, "WPF11")])) for L in lengths], " | "), "   ahead/level/behind: ", join([join(tally[(cost, L)], "/") for L in lengths], "  "))
end
