using Serialization, Printf, Statistics

# Scores of pricing.jl runs. One parameter per method for all groups, the single best on past
# decisions whose prices are known (ties to the choice nearest equal weights, which is the last
# parameter of every grid). The first WARM decisions are unscored. Score = profit lost against a
# clairvoyant summed over groups and months, equal weights on every earlier price = 100.
# t over groups, and over months (totals over groups per month, Newey-West with 6 lags).
# julia score.jl FILE...
warm = parse(Int, get(ENV, "WARM", "24")); tune = parse(Int, get(ENV, "TUNE", "1000"))
runs = deserialize.(ARGS); r1 = runs[1]
low, high = parse.(Int, split(get(ENV, "LEVELS", "0:100000"), ":"))
all_results = [(x, s) for r in runs for (x, s) in zip(r.results, r.series)]
results = [x for (x, s) in all_results if low <= length(unique(round.(s[1:r1.N], sigdigits = 4))) <= high]
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
newey(d, L) = (n = length(d); m = mean(d); e = d .- m; g(l) = sum(e[(l + 1):n] .* e[1:(n - l)]) / n; m / sqrt(max((g(0) + 2 * sum((1 - l / (L + 1)) * g(l) for l in 1:L)) / n, 1e-300)))
methods = ["last", "SAA 2y", "SAA rescaled", "windowing", "smoothing", "WPF11", "WPF22", "windowing rescaled", "smoothing rescaled", "WPF11 rescaled", "WPF22 rescaled"]
T = size(results[1]["SAA"], 1)
@printf("%d groups, decisions %d, scored %d\n", length(results), T, T - warm)
for (h, H) in enumerate(r1.holds), (s, γ) in enumerate(r1.costs)
        scored = (warm + 1):(T - H + 1)
        best = [x["clairvoyant"][d, 1, s, h] for d in scored, x in results]
        lost = Dict{String, Matrix{Float64}}(); hindsight = Dict{String, Float64}(); picks = Dict{String, Vector{Int}}()
        lost["SAA"] = best .- [x["SAA"][d, 1, s, h] for d in scored, x in results]
        base = sum(lost["SAA"])
        for m in methods
                nest = endswith(m, "rescaled") ? "SAA rescaled" : "SAA"
                grid = m in ("last", "SAA 2y", "SAA rescaled")
                P = [grid ? x[m][:, :, s, h] : hcat(x[m][:, :, s, h], x[nest][:, 1, s, h]) for x in results]
                total = sum(P); K = size(total, 2)
                pick = [d - H < 1 ? K : last_best(vec(sum(total[max(1, d - H - tune + 1):(d - H), :], dims = 1))) for d in scored]
                lost[m] = best .- [P[i][d, pick[j]] for (j, d) in enumerate(scored), i in eachindex(P)]
                hindsight[m] = 100 * minimum(sum(best) .- vec(sum(total[scored, :], dims = 1))) / base
                picks[m] = [count(==(k), pick) for k in 1:K]
        end
        @printf("hold %d, cost %.1f, SAA loses %4.1f%% |", H, γ, 100 * base / sum(best))
        for m in methods; @printf(" %s %.1f", replace(m, "windowing" => "win", "smoothing" => "smo", " rescaled" => "-r"), 100 * sum(lost[m]) / base); end
        println()
        @printf("     hindsight best: smo %.1f, WPF11 %.1f, WPF22 %.1f | t over groups / months:", hindsight["smoothing"], hindsight["WPF11"], hindsight["WPF22"])
        for (a, b) in [("WPF11", "SAA"), ("WPF11", "smoothing"), ("WPF22", "SAA"), ("WPF22", "smoothing"), ("WPF11", "last"), ("WPF22", "SAA rescaled")]
                d = lost[a] .- lost[b]; g = vec(sum(d, dims = 1)); w = vec(sum(d, dims = 2))
                @printf(" %s-%s %.1f/%.1f,", a, replace(b, "smoothing" => "smo", "SAA rescaled" => "SAA-r"), mean(g) / (std(g) / sqrt(length(g))), newey(w, 6))
        end
        println("\n     picks smo ", join(picks["smoothing"], " "), " | WPF11 ", join(picks["WPF11"], " "), " | WPF22 ", join(picks["WPF22"], " "))
end
