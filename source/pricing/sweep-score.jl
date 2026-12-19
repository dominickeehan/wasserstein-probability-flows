using Serialization, Printf, Statistics
# Scores of joint-sweep.jl on the last 50% of the weeks. Profit lost against a seller who knows next week's prices, with
# equal weights = 100. Each week uses the value of most total profit so far since the first 25% (or over the last
# 40, 20 or 10 weeks), ties to the one nearest equal weights. Every method has the last week only and equal weights too.
# t compares WPF with smoothing over weeks (Newey-West with 4 lags), negative when WPF is better.
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
function newey_west(d, lags = 4); e = d .- mean(d); n = length(d); v = sum(abs2, e) / n + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):n] .* e[1:(n - l)]) / n for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / n); end
runs = [deserialize("temp/bidding/out/sweep/" * f) for f in readdir("temp/bidding/out/sweep")]
group(r) = startswith(r.name, "random") ? "random " * split(r.name, "-")[2] : startswith(r.name, "category") ? "categories" : "all products"
function results(r, s, thin, window)

        A = reduce(hcat, [p[:, s] for p in r.profits])'; best = [b[s] for b in r.clairvoyant]; test = (ceil(Int, 0.5 * r.W) + 2 - r.first_week):length(best); past = [zeros(1, size(A, 2)); cumsum(A, dims = 1)]
        sizes = [length(r.windows), length(r.shares), length(r.λ1), length(r.λ2)]; starts = 2 .+ [0; cumsum(sizes)[1:3]]
        score(v) = 100 * (sum(best[test]) - sum(v)) / (sum(best[test]) - sum(A[test, 2]))
        paths = map(1:4) do m
                g = [1; (starts[m] + 1):thin:(starts[m] + sizes[m]); 2]
                [A[d, g[last_best(past[d, g] .- past[max(1, d - window), g])]] for d in test]
        end
        hindsight = [minimum(score(A[test, k]) for k in [1; (starts[m] + 1):(starts[m] + sizes[m]); 2]) for m in 1:4]
        return (scores = score.(paths), t = [newey_west(paths[2] .- paths[m]) for m in 3:4], hindsight = hindsight, last = score(A[test, 1]))
end
order = ["all products", "categories", "random 100", "random 50", "random 25", "random 10", "random 5"]
println(length(runs), " runs. All values, tuned on every past week. Better / worse = number of subsets with t below -2 / above 2 against smoothing")
for s in 1:3
        println("\ncost ", [0.3, 0.5, 0.7][s], "                    subsets |  last window smooth WPF11 WPF22 | WPF11 better/worse, WPF22 better/worse | best in hindsight: smooth WPF11 WPF22")
        for chain in ("coles", "woolworths"), g in order
                R = [results(r, s, 1, 1000) for r in runs if r.chain == chain && group(r) == g]; isempty(R) && continue
                count_t(m, f) = count(x -> f(x.t[m]), R); M = mean(x.scores for x in R); H = mean(x.hindsight for x in R)
                @printf("%-11s %-13s %3d | %5.1f %5.1f %5.1f %5.1f %5.1f | %2d/%2d  %2d/%2d | %5.1f %5.1f %5.1f\n", chain, g, length(R), mean(x.last for x in R), M..., count_t(1, <=(-2)), count_t(1, >=(2)), count_t(2, <=(-2)), count_t(2, >=(2)), H[2:4]...)
        end
end
println("\nmean over every subset and cost, by list of values and tuning window: window smooth WPF11 WPF22 | WPF11 better/worse, WPF22 better/worse")
for (name, thin) in (("all values", 1), ("every 2nd", 2), ("every 3rd", 3), ("every 5th", 5)), window in (1000, 40, 20, 10)
        R = [results(r, s, thin, window) for r in runs for s in 1:3]; M = mean(x.scores for x in R)
        @printf("%-11s %-14s | %5.1f %5.1f %5.1f %5.1f | %3d/%3d %3d/%3d of %d\n", name, window == 1000 ? "all past" : "last $window weeks", M..., count(x -> x.t[1] <= -2, R), count(x -> x.t[1] >= 2, R), count(x -> x.t[2] <= -2, R), count(x -> x.t[2] >= 2, R), length(R))
end
if "each" in ARGS
        println("\nevery subset at cost 0.5: smooth WPF11 WPF22 | t WPF11, WPF22")
        for r in sort(runs, by = r -> (r.chain, r.name)); x = results(r, 2, 1, 1000); @printf("%-11s %-16s %4d | %5.1f %5.1f %5.1f | %5.1f %5.1f\n", r.chain, r.name, r.n, x.scores[2:4]..., x.t...); end
end
if "range" in ARGS
        # Pooled test over subsets: mean difference from smoothing in points and its t over the random draws and categories.
        println("\nWPF minus smoothing in points, mean over subsets (all values, all past), and share of subsets with WPF lower")
        for chain in ("coles", "woolworths"), s in 1:3
                R = [results(r, s, 1, 1000).scores for r in runs if r.chain == chain && r.name != "all"]; @printf("%-11s cost %.1f | WPF11 %+.2f, lower in %2d of %d | WPF22 %+.2f, lower in %2d of %d | WPF22 minus window %+.2f, lower in %2d\n", chain, [0.3, 0.5, 0.7][s], mean(x[3] - x[2] for x in R), count(x -> x[3] < x[2] - 1e-9, R), length(R), mean(x[4] - x[2] for x in R), count(x -> x[4] < x[2] - 1e-9, R), length(R), mean(x[4] - x[1] for x in R), count(x -> x[4] < x[1] - 1e-9, R))
        end
        println("\nall products, WPF22 against smoothing and windowing: t over weeks at each cost, first and second half of the test")
        for r in runs, s in 1:3; r.name == "all" || continue; x = results(r, s, 1, 1000); @printf("%-11s cost %.1f | smooth %.1f WPF22 %.1f window %.1f | t %.1f\n", r.chain, [0.3, 0.5, 0.7][s], x.scores[2], x.scores[4], x.scores[1], x.t[2]); end
end
