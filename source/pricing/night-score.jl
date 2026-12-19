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
println(length(runs), " runs\ncolumns: last window smooth WPF11 WPF22 | WPF22 minus smoothing (t over groups, lower/higher) | minus windowing | minus WPF11 (t)")
println("\nMAIN TEST, categories at the six unseen supermarkets"); for v in ("dollars", "normalised"), s in 1:3; line("$v", [results(r, s) for r in pick(unseen, "groups", v)], s); end
println("\neach supermarket, groups"); for c in [unseen; seen; brands], v in ("dollars", "normalised"), s in 1:3; line("$c $v", [results(r, s) for r in pick([c], "groups", v)], s); end
println("\nall products together"); for c in [unseen; seen; brands; rest], v in ("dollars", "normalised"), s in 1:3; for r in pick([c], "all", v); x = results(r, s); isnothing(x) || @printf("%-12s %-10s cost %.1f n %4d | %5.1f %5.1f %5.1f %5.1f %5.1f | t of WPF22 against window %.1f smooth %.1f WPF11 %.1f\n", c, v, [0.3, 0.5, 0.7][s], r.n, x.last, x.scores..., x.t...); end; end
println("\nrandom draws"); for c in [seen; brands; rest; unseen], v in ("dollars", "normalised"), s in 1:3; line("$c $v", [results(r, s) for r in pick([c], "random", v)], s); end
println("\nrandom draws by size, all supermarkets"); for size in (10, 25, 50, 100), v in ("dollars", "normalised"), s in 1:3; line("size $size $v", [results(r, s) for r in runs if r.variant == v && startswith(r.name, "random $size ")], s); end
println("\nchecks on the main test, dollars and normalised"); for v in ("dollars", "normalised"), (label, options) in (("24 values for window, smooth", (; thin = 1)), ("tuned on last 52 weeks", (; window = 52)), ("tuned on last 26 weeks", (; window = 26)), ("tuned on last 13 weeks", (; window = 13)), ("first half of the test", (; part = 1)), ("second half of the test", (; part = 2))), s in 1:3; line("$v $label"[1:min(end, 30)], [results(r, s; options...) for r in pick(unseen, "groups", v)], s); end
