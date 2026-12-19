using Serialization, Printf, Statistics
# Scores of joint-roll.jl on the last 50% of the weeks. Each week uses the single value with the most total profit
# over every week since the first 25%. Total profit lost against a seller who knows next week's prices, with equal weights = 100.
# t compares WPF11 with smoothing over weeks (Newey-West with 4 lags), negative when WPF11 is better.
chains = ["coles", "woolworths", "billa", "spar", "hofer", "sparsi", "aeon", "parknshop", "watsons", "jasons", "metro", "walmart", "loblaws", "nofrills", "voila", "saveonfoods", "tandt", "galleria"]
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
function newey_west(d, lags = 4); e = d .- mean(d); n = length(d); v = sum(abs2, e) / n + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):n] .* e[1:(n - l)]) / n for l in 1:lags); return mean(d) / sqrt(v / n); end
for s in (2, 1, 3)
        println("\ncost ", [0.3, 0.5, 0.7][s], "\nchain       products test weeks |  last window smooth WPF11 |    t | best in hindsight: smooth WPF11 | λ used (10%, 90%) | distances (10%, 50%, 90%)"); all = []
        for c in chains
                f = "temp/bidding/out/joint-$(c == "sparsi" ? "sparSi" : c).jls"; isfile(f) || continue
                r = deserialize(f); A = reduce(hcat, [p[:, s] for p in r.profits])'; best = [b[s] for b in r.clairvoyant]; test = (ceil(Int, 0.5 * r.W) + 2 - r.first_week):length(best); past = cumsum(A, dims = 1)
                score(v) = 100 * (sum(best[test]) - sum(v)) / (sum(best[test]) - sum(A[test, 2])); groups = [[1; 3:12; 2], [1; 13:22; 2], [1; 23:32; 2]]
                picks = [[g[last_best(past[d - 1, g])] for d in test] for g in groups]; paths = [[A[d, k] for (d, k) in zip(test, p)] for p in picks]; v = score.(paths)
                λ = sort([k == 1 ? 0.0 : k == 2 ? Inf : r.penalties[k - 22] for k in picks[3]]); t = newey_west(paths[2] .- paths[3]); push!(all, (c, score(A[test, 1]), v..., isnan(t) ? 0.0 : t))
                @printf("%-12s %5d %3d | %5.1f %5.1f %5.1f %5.1f | %5.1f | %5.1f %5.1f | %.3g to %.3g | %.2f %.2f %.2f\n", c, r.n, length(test), all[end][2:6]..., minimum(score(A[test, k]) for k in groups[2]), minimum(score(A[test, k]) for k in groups[3]), λ[ceil(Int, 0.1 * length(λ))], λ[ceil(Int, 0.9 * length(λ))], r.distances...)
        end
        @printf("mean of %d chains | %5.1f %5.1f %5.1f %5.1f | WPF11 ahead: %s | behind: %s\n", length(all), [mean(a[k] for a in all) for k in 2:5]..., join([a[1] for a in all if a[6] <= -2], " "), join([a[1] for a in all if a[6] >= 2], " "))
end
