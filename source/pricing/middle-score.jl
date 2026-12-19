using Serialization, Printf, Statistics
# Scores of middle.jl with every method taking the middle of its tied parameters, then WPF11's gain by the number of modes of each
# product's prices. Modes are the peaks (at least 5% of the highest) of a Gaussian kernel density with Silverman's bandwidth, as in
# modality-kde.jl, on the prices in plain currency of the weeks before the test. Levels are distinct prices in the same weeks.
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = length(p) < 3 || std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))
ranks(v) = (o = sortperm(v); q = zeros(length(v)); i = 1; while i <= length(v); j = i; while j < length(v) && v[o[j + 1]] == v[o[i]]; j += 1; end; q[o[i:j]] .= (i + j) / 2; i = j + 1; end; q)
function modes(x)
        σ = std(x); if σ < 1e-9; return 1; end
        iqr = quantile(x, 0.75) - quantile(x, 0.25); h = 0.9 * (iqr > 1e-9 ? min(σ, iqr / 1.34) : σ) * length(x)^(-1 / 5); grid = range(minimum(x) - 3h, maximum(x) + 3h, length = 1024); f = [sum(exp(-0.5 * ((g - v) / h)^2) for v in x) for g in grid]
        return count(i -> f[i] > f[i - 1] && f[i] >= f[i + 1] && f[i] >= 0.05 * maximum(f), 2:1023)
end
middle(v) = (g = findall(>=(maximum(v) - 1e-5), v); g[div(end + 1, 2)])
function tune(A, test); past = cumsum(Float64.(A), dims = 2); return [Float64(A[a, d, middle(view(past, a, d - 1, :))]) for a in axes(A, 1), d in test]; end
chains = [c for c in ("woolworths", "coles", "billa", "spar", "hofer", "sparSi", "aeon", "watsons", "jasons", "parknshop", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria") if isfile("temp/bidding/out/middle/$c.jls")]
products = []
for c in chains
        r = deserialize("temp/bidding/out/middle/$c.jls"); first_test = first(r.test) + r.first_week - 1; m = [modes(r.prices[1:(first_test - 1), a]) for a in axes(r.prices, 2)]; l = [length(unique(r.prices[1:(first_test - 1), a])) for a in axes(r.prices, 2)]
        for s in 1:3
                best = r.best[s][:, r.test]; equal = Float64.(r.profits[s][1][:, r.test, end]); last_week = Float64.(r.profits[s][1][:, r.test, 1]); M = [tune(A, r.test) for A in r.profits[s]]; H = length(r.test); score(x, h = 1:H) = 100 * sum(best[:, h] .- x[:, h]) / sum(best[:, h] .- equal[:, h])
                t(o) = (d = M[o] .- M[3]; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))))
                push!(products, [(; chain = c, s, modes = m[a], levels = l[a], lost = [sum(best[a, :] .- x[a, :]) / r.typical[a] / H for x in (equal, M...)]) for a in axes(best, 1)]...)
                println((c, s, size(best, 1), H, round.((score(last_week), score.(M)...), digits = 1), round.((t(2)..., t(1)...), digits = 1), [round.(score.(M, Ref(h)), digits = 1) for h in (1:div(H, 2), (div(H, 2) + 1):H)]))
        end
end
winners = ("woolworths", "coles", "billa")
for (what, f, groups) in (("modes", r -> r.modes, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 99)]), ("price levels", r -> r.levels, [(1, 2), (3, 3), (4, 5), (6, 8), (9, 999)])), (label, keep) in (("all", r -> true), ("without Woolworths, Coles, Billa", r -> !(r.chain in winners)), ("Woolworths, Coles, Billa", r -> r.chain in winners)), s in 1:3
        R = [r for r in products if r.s == s && keep(r)]; isempty(R) && continue; d = [r.lost[4] - r.lost[3] for r in R]
        @printf("%s, %s, cost %.1f, rank correlation with WPF11 minus smoothing %.2f |", what, label, [0.3, 0.5, 0.7][s], cor(ranks(f.(R)), ranks(d)))
        for (a, b) in groups; k = [r for r in R if a <= f(r) <= b]; isempty(k) && continue; e = sum(r.lost[1] for r in k); @printf(" %s: n %d, %.1f %.1f %.1f (t %.1f) |", a == b ? "$a" : b > 90 ? "$(a)+" : "$a-$b", length(k), [100 * sum(r.lost[j] for r in k) / e for j in 2:4]..., t_products([r.lost[4] - r.lost[3] for r in k])); end; println()
end
println("by supermarket: mean modes, share with one mode, share with 2 or 3, median levels, WPF11 minus smoothing in points at cost 0.5")
for c in chains; R = [r for r in products if r.chain == c && r.s == 2]; e = sum(r.lost[1] for r in R); @printf("%-12s %.1f %.2f %.2f %.0f %+.1f\n", c, mean(r.modes for r in R), mean(r.modes == 1 for r in R), mean(2 <= r.modes <= 3 for r in R), median(r.levels for r in R), 100 * sum(r.lost[4] - r.lost[3] for r in R) / e); end
println("one-mode products with one or two price levels: ", round(mean(r.levels <= 2 for r in products if r.modes == 1 && r.s == 2), digits = 2))
for s in 1:3; G = [(R = [r for r in products if r.chain == c && r.s == s]; e = sum(r.lost[1] for r in R); (mean(r.modes for r in R), median(r.levels for r in R), 100 * sum(r.lost[4] - r.lost[3] for r in R) / e, 100 * sum(r.lost[4] - r.lost[2] for r in R) / e)) for c in chains]
        @printf("cost %.1f over %d supermarkets: rank correlation of WPF11's gap to smoothing with mean modes %.2f, with median levels %.2f | mean gap to smoothing %+.2f (t %.1f), to windowing %+.2f (t %.1f)\n", [0.3, 0.5, 0.7][s], length(G), cor(ranks(getindex.(G, 1)), ranks(getindex.(G, 3))), cor(ranks(getindex.(G, 2)), ranks(getindex.(G, 3))), mean(getindex.(G, 3)), t_products(getindex.(G, 3)), mean(getindex.(G, 4)), t_products(getindex.(G, 4))); end
