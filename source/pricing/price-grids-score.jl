# Scores of price-grids.jl. Windows ⌈LogRange(1, W, 30)⌉, smoothing and DLBA's ρ/ε {0} ∪ LogRange(1e-3, 1, 30), λ times the product's price {0} ∪ LogRange(1, 1e3, 30) ∪ {∞}
# and the radius over the product's price {0} ∪ LogRange(1e-3, 1, 30), also from 1e-5. The price is the median of the first quarter. WPF11 with the old λ in plain
# currency (equal-lists.jl) is scored on the same products and weeks.
using Serialization, Printf, Statistics
include("dro-pricing.jl")
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))
mid(g) = g[div(end + 1, 2)]; middle(v) = mid(findall(>=(maximum(v) - 1e-5), v))
middle2(V) = (G = findall(>=(maximum(V) - 1e-5), V); e = mid(sort(unique(g[2] for g in G))); (mid(sort([g[1] for g in G if g[2] == e])), e))
ratios = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]; radii = [0.0; collect(logrange(1e-3, 1, 30))]; small = [0.0; collect(logrange(1e-5, 1, 30))]; all_radii = [radii; small]; tally = zeros(Int, 3, 4, 3); mean_gap = zeros(3, 4)
tune(A, test) = (A = Float64.(A); S = cumsum(A, dims = 2); [A[a, d, middle(view(S, a, d - 1, :))] for a in axes(A, 1), d in test])
chains = [c for c in ("woolworths", "coles", "billa", "spar", "hofer", "sparSi", "aeon", "watsons", "jasons", "parknshop", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria") if isfile("temp/bidding/out/price-grids/$c.jls")]
for c in chains
        r = deserialize("temp/bidding/out/price-grids/$c.jls"); old = deserialize("temp/bidding/out/equal-lists/$c.jls"); old.thirty[1:length(r.thirty)] == r.thirty && old.test == r.test || error("different products"); N, H = size(r.best[1]); n = length(ratios); P = zeros(N, H, n, length(all_radii), 3)
        Threads.@threads for a in 1:N; for d in 1:H
                T = r.first_week + d - 2; p = r.prices[1:T, a]; v = sort(unique(p)); at = [searchsortedfirst(v, z) for z in p]; truth = r.prices[T + 1, a]
                for (i, ρ) in enumerate(ratios); w = W1_DLBA_weights(T, ρ); q = zeros(length(v)); for t in 1:T; q[at[t]] += w[t]; end
                        for s in 1:3, (j, ε) in enumerate(all_radii); cost = r.costs[s] * r.typical[a]; x, _ = W1_DRO_price(v, q, ε * r.typical[a], cost); x <= truth + 1e-9 && (P[a, d, i, j, s] = x - cost); end; end
        end; end
        for s in 1:3
                best = r.best[s][:, r.test]; equal = Float64.(r.profits[s][1][:, r.test, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); window, smooth, wpf = tune.(r.profits[s], Ref(r.test)); before = tune(old.profits[s][3][1:N, :, :], r.test)
                ball(J) = (C = cumsum(P[:, :, :, J, s], dims = 2); g = [middle2(C[a, d - 1, :, :]) for a in 1:N, d in r.test]; ([P[a, d, g[a, k][1], J[g[a, k][2]], s] for a in 1:N, (k, d) in enumerate(r.test)], 100 * mean(x[2] == 1 for x in g))); (dlba, zero1), (dlba2, zero2) = ball(1:31), ball(32:62); equal_ball = tune(P[:, :, n, 1:31, s], r.test)
                t(x) = (d = x .- wpf; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))); rivals = (window, smooth, dlba, before); ts = t.(rivals)
                for k in 1:4; tally[s, k, maximum(ts[k]) <= -2 ? 1 : minimum(ts[k]) >= 2 ? 3 : 2] += 1; mean_gap[s, k] += (score(wpf) - score(rivals[k])) / length(chains); end
                @printf("%s %.1f %d %d | window %.1f smooth %.1f DRO %.1f DLBA %.1f WPF11 %.1f | t window %.1f %.1f smooth %.1f %.1f DLBA %.1f %.1f | old WPF11 %.1f, t new against old %.1f %.1f | DLBA with radius from 1e-5 %.1f, radius 0 chosen %.0f%% and %.0f%%\n", c, r.costs[s], N, length(r.test), score(window), score(smooth), score(equal_ball), score(dlba), score(wpf), ts[1]..., ts[2]..., ts[3]..., score(before), ts[4]..., score(dlba2), zero1, zero2); flush(stdout)
        end
end
for s in 1:3, (k, o) in enumerate(("windowing", "smoothing", "DLBA", "WPF11 with the old λ")); println("cost ", [0.3, 0.5, 0.7][s], " WPF11 against ", o, " ahead / level / behind ", tally[s, k, :], ", mean gap ", round(mean_gap[s, k], digits = 2)); end
