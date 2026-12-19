# DLBA on the products, weeks and tuning of middle.jl. Weights have 24 values of ρ╱ε plus last week's price and equal weights, and
# the radius is 0 or 10^-3 to 10^2 in plain currency (two values a factor of 10). Ties in tuning take the middle radius
# and then the middle ρ╱ε. DLBA at radius 0 only uses the weights.
using Serialization, Printf, Statistics
include("dro-pricing.jl")
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))
mid(g) = g[div(end + 1, 2)]; middle(v) = mid(findall(>=(maximum(v) - 1e-5), v))
middle2(V) = (G = findall(>=(maximum(V) - 1e-5), V); e = mid(sort(unique(g[2] for g in G))); (mid(sort([g[1] for g in G if g[2] == e])), e))
ratios = [1.0; [10.0^(k / 8) for k in -1:-1:-24]; 0.0]; radii = [0.0; 10.0 .^ (-3:0.5:2)]; summary = []
for c in ("woolworths", "coles", "billa", "spar", "hofer", "sparSi", "aeon", "watsons", "jasons", "parknshop", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria")
        r = deserialize("temp/bidding/out/middle/$c.jls"); N, H = size(r.best[1]); P = zeros(Float64, N, H, length(ratios), length(radii), 3); W = [[W1_DLBA_weights(r.first_week + d - 2, ρ) for ρ in ratios] for d in 1:H]
        Threads.@threads for a in 1:N
                for d in 1:H
                        T = r.first_week + d - 2; p = r.prices[1:T, a]; v = sort(unique(p)); at = [searchsortedfirst(v, z) for z in p]; truth = r.prices[T + 1, a]
                        for (i, w) in enumerate(W[d])
                                q = zeros(length(v)); for t in 1:T; q[at[t]] += w[t]; end
                                for s in 1:3, (j, ε) in enumerate(radii); cost = r.costs[s] * r.typical[a]; x, _ = W1_DRO_price(v, q, ε, cost); x <= truth + 1e-9 && (P[a, d, i, j, s] = x - cost); end
                        end
                end
        end
        for s in 1:3
                best = r.best[s][:, r.test]; equal = Float64.(r.profits[s][1][:, r.test, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); C = cumsum(P[:, :, :, :, s], dims = 2)
                old = [(S = cumsum(Float64.(A), dims = 2); [Float64(A[a, d, middle(view(S, a, d - 1, :))]) for a in 1:N, d in r.test]) for A in r.profits[s]]
                weights_only = [P[a, d, middle(C[a, d - 1, :, 1]), 1, s] for a in 1:N, d in r.test]; picks = [middle2(C[a, d - 1, :, :]) for a in 1:N, d in r.test]; full = [P[a, d, picks[a, k]..., s] for a in 1:N, (k, d) in enumerate(r.test)]
                hind = 100 * (sum(best) - sum(maximum(sum(P[a, r.test, :, :, s], dims = 1)) for a in 1:N)) / sum(best .- equal); hind0 = 100 * (sum(best) - sum(maximum(sum(P[a, r.test, :, 1, s], dims = 1)) for a in 1:N)) / sum(best .- equal); hindW = 100 * (sum(best) - sum(maximum(sum(Float64.(r.profits[s][3][a, r.test, :]), dims = 1)) for a in 1:N)) / sum(best .- equal)
                t(x) = (d = x .- old[3]; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))); g = (score.(old)..., score(weights_only), score(full)); push!(summary, (c, s, g, t(full), t(weights_only)))
                abs(score(P[:, r.test, end, 1, s]) - 100) < 0.5 || println("check: equal weights at radius 0 score ", score(P[:, r.test, end, 1, s]))
                @printf("%-12s cost %.1f | window %.1f smooth %.1f WPF11 %.1f DLBA %.1f, weights only %.1f | WPF11 against DLBA t %.1f %.1f, against weights only %.1f %.1f | hindsight WPF11 %.1f DLBA %.1f weights only %.1f | radius 0 chosen %.0f%%, median chosen %.3g\n", c, r.costs[s], g[1:3]..., g[5], g[4], t(full)..., t(weights_only)..., hindW, hind, hind0, 100 * mean(p[2] == 1 for p in picks), radii[round(Int, median(p[2] for p in picks))]); flush(stdout)
        end
end
for s in 1:3; G = [x for x in summary if x[2] == s]; for (name, k, i) in (("DLBA", 4, 5), ("DLBA weights only", 5, 4)); @printf("cost %.1f, WPF11 against %s: ahead %d, behind %d, lower score %d of %d, mean gap %+.2f\n", [0.3, 0.5, 0.7][s], name, count(x -> maximum(x[k]) <= -2, G), count(x -> minimum(x[k]) >= 2, G), count(x -> x[3][3] < x[3][i], G), length(G), mean(x[3][3] - x[3][i] for x in G)); end; end
