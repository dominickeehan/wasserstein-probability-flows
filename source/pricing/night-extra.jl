using Serialization, Printf, Statistics
# Scores of joint-night.jl on the last 50% of the weeks, as in sweep-score.jl. Profit lost against a seller who knows next week's
# prices, with equal weights = 100. Lists of about 12 values per method ("fine" gives windowing and smoothing all 24).
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
function newey_west(d, lags = 4); e = d .- mean(d); n = length(d); v = sum(abs2, e) / n + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):n] .* e[1:(n - l)]) / n for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / n); end
t_mean(v) = length(v) < 3 || std(v) < 1e-12 ? 0.0 : mean(v) / (std(v) / sqrt(length(v)))
runs = [deserialize("temp/bidding/out/night/" * f) for f in readdir("temp/bidding/out/night")]
kind(r) = r.name == "all" ? "all" : startswith(r.name, "group") ? "groups" : "random"
function results(r, s; thin = 2, window = 1000, part = 0)

        A = reduce(hcat, [p[:, s] for p in r.profits])'; best = [b[s] for b in r.clairvoyant]; test = (ceil(Int, 0.5 * r.W) + 2 - r.first_week):length(best); past = [zeros(1, size(A, 2)); cumsum(A, dims = 1)]
        part == 1 && (test = test[1:div(end, 2)]); part == 2 && (test = test[(div(end, 2) + 1):end])
        sizes = [length(r.windows), length(r.shares), length(r.λ1), length(r.λ2)]; starts = 2 .+ [0; cumsum(sizes)[1:3]]; base = sum(best[test]) - sum(A[test, 2]); base < 1e-9 && return nothing
        score(v) = 100 * (sum(best[test]) - sum(v)) / base
        paths = map(1:4) do m; g = [1; (starts[m] + 1):(m <= 2 ? thin : 1):(starts[m] + sizes[m]); 2]; [A[d, g[last_best(past[d, g] .- past[max(1, d - window), g])]] for d in test]; end
        return (scores = score.(paths), t = [newey_west(paths[m] .- paths[4]) for m in 1:3], hindsight = [minimum(score(A[test, k]) for k in [1; (starts[m] + 1):(starts[m] + sizes[m]); 2]) for m in 1:4], last = score(A[test, 1]))
end
unseen = ["billa", "spar", "parknshop", "jasons", "watsons", "aeon"]; seen = ["coles", "woolworths"]; brands = ["metro", "loblaws", "nofrills"]; rest = ["hofer", "sparSi", "walmart", "voila", "saveonfoods", "tandt", "galleria"]
function line(label, R, s)

        R = filter(!isnothing, R); isempty(R) && return; M = mean(x.scores for x in R); d(a) = [x.scores[4] - x.scores[a] for x in R]
        @printf("%-30s cost %.1f n %3d | %5.1f %5.1f %5.1f %5.1f %5.1f | %+5.2f (%4.1f, %3d/%3d) | %+5.2f (%4.1f, %3d/%3d) | %+5.2f (%4.1f)\n", label, [0.3, 0.5, 0.7][s], length(R), mean(x.last for x in R), M..., mean(d(2)), t_mean(d(2)), count(<(-1e-9), d(2)), count(>(1e-9), d(2)), mean(d(1)), t_mean(d(1)), count(<(-1e-9), d(1)), count(>(1e-9), d(1)), mean(d(3)), t_mean(d(3)))
end
pick(chains, k, v) = [r for r in runs if r.chain in chains && kind(r) == k && r.variant == v]

R = Dict((r.chain, r.variant, r.name, s) => results(r, s) for r in runs for s in 1:3); filter!(p -> !isnothing(p[2]), R)
groupof(c) = c in unseen ? "six main-test" : c in seen ? "Coles, Woolworths" : c in brands ? "brands, Canada" : "other seven"
println("same runs in dollars and normalised, WPF11 and WPF22, dollars minus normalised (t)")
for k in ("groups", "random", "all"), s in 1:3
        keys_ = [(c, n) for (c, v, n, q) in keys(R) if v == "dollars" && q == s && haskey(R, (c, "normalised", n, s)) && (n == "all" ? "all" : startswith(n, "group") ? "groups" : "random") == k]
        for m in (3, 4); d = [R[(c, "dollars", n, s)].scores[m] - R[(c, "normalised", n, s)].scores[m] for (c, n) in keys_]; @printf("%-7s cost %.1f %s n %3d: %5.1f and %5.1f, %+5.2f (%4.1f)\n", k, [0.3, 0.5, 0.7][s], m == 3 ? "WPF11" : "WPF22", length(d), mean(R[(c, "dollars", n, s)].scores[m] for (c, n) in keys_), mean(R[(c, "normalised", n, s)].scores[m] for (c, n) in keys_), mean(d), t_mean(d)); end
end
println("\nhindsight best parameter, main test in dollars: window smooth WPF11 WPF22, then tuned")
for c in [[unseen]; [[u] for u in unseen]], s in 1:3; v = [R[(r.chain, "dollars", r.name, s)] for r in pick(c, "groups", "dollars") if haskey(R, (r.chain, "dollars", r.name, s))]; @printf("%-12s cost %.1f n %3d | %5.1f %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f %5.1f\n", length(c) > 1 ? "all six" : c[1], [0.3, 0.5, 0.7][s], length(v), mean(x.hindsight for x in v)..., mean(x.scores for x in v)...); end
println("\nevery test in dollars: WPF22 better/level/worse than smoothing, than windowing, better than both; who is lowest")
for v in ("dollars", "normalised"), g in ("six main-test", "Coles, Woolworths", "brands, Canada", "other seven", "any"); X = [x.scores for (k, x) in R if k[2] == v && (g == "any" || groupof(k[1]) == g)]; c(a) = (count(x -> x[4] < x[a] - 1e-9, X), count(x -> abs(x[4] - x[a]) <= 1e-9, X), count(x -> x[4] > x[a] + 1e-9, X)); low = [count(x -> x[m] < minimum(x[setdiff(1:4, m)]) - 1e-9, X) for m in 1:4]
        println(rpad(v, 11), rpad(g, 19), length(X), " tests | smoothing ", c(2), " windowing ", c(1), " | alone lowest window, smooth, WPF11, WPF22 ", low); end
println("\nBilla categories in dollars, cost 0.5 and 0.7"); for r in pick(["billa"], "groups", "dollars"); a = R[("billa", "dollars", r.name, 2)]; b = R[("billa", "dollars", r.name, 3)]; @printf("%-10s n %3d | %5.1f %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f %5.1f\n", r.name, r.n, a.scores..., b.scores...); end
