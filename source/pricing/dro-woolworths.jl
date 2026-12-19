# DLBA on the products, weeks and tuning of middle.jl. Weights have 24 values of ρ╱ε plus last week's price and equal weights, and
# the radius is 0 or 10^-3 to 10^2 in plain currency (two values a factor of 10). Ties in tuning take the middle radius
# and then the middle ρ╱ε. DLBA at radius 0 only uses the weights.
using Serialization, Printf, Statistics
include("dro-pricing.jl")
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))
mid(g) = g[div(end + 1, 2)]; middle(v) = mid(findall(>=(maximum(v) - 1e-5), v))
middle2(V) = (G = findall(>=(maximum(V) - 1e-5), V); e = mid(sort(unique(g[2] for g in G))); (mid(sort([g[1] for g in G if g[2] == e])), e))
# Woolworths only, with the first grid and a finer and wider one, and W1-DRO with equal weights (only the radius is tuned).
r = deserialize("temp/bidding/out/middle/woolworths.jls"); N, H = size(r.best[1])
for (label, ratios, radii) in (("first grid", [1.0; [10.0^(k / 8) for k in -1:-1:-24]; 0.0], [0.0; 10.0 .^ (-3:0.5:2)]), ("finer grid", [1.0; 1 ./ [2; 3; 4; 5; 6; 7; 8; 9; 10 .^ range(1, 3.5, 41)]; 0.0], [0.0; 10.0 .^ (-6:0.125:2)]))
        P = zeros(N, H, length(ratios), length(radii), 3); W = [[W1_DLBA_weights(r.first_week + d - 2, ρ) for ρ in ratios] for d in 1:H]
        Threads.@threads for a in 1:N; for d in 1:H
                T = r.first_week + d - 2; p = r.prices[1:T, a]; v = sort(unique(p)); at = [searchsortedfirst(v, z) for z in p]; truth = r.prices[T + 1, a]
                for (i, w) in enumerate(W[d]); q = zeros(length(v)); for t in 1:T; q[at[t]] += w[t]; end
                        for s in 1:3, (j, ε) in enumerate(radii); cost = r.costs[s] * r.typical[a]; x, _ = W1_DRO_price(v, q, ε, cost); x <= truth + 1e-9 && (P[a, d, i, j, s] = x - cost); end; end
        end; end
        println(label, ": ", length(ratios), " values of ρ/ε, ", length(radii), " radii")
        for s in 1:3
                best = r.best[s][:, r.test]; equal = P[:, r.test, end, 1, s]; score(x) = 100 * sum(best .- x) / sum(best .- equal); C = cumsum(P[:, :, :, :, s], dims = 2); A = Float64.(r.profits[s][3]); S = cumsum(A, dims = 2); wpf = [A[a, d, middle(view(S, a, d - 1, :))] for a in 1:N, d in r.test]
                picks = [middle2(C[a, d - 1, :, :]) for a in 1:N, d in r.test]; dlba = [P[a, d, picks[a, k]..., s] for a in 1:N, (k, d) in enumerate(r.test)]; je = [middle(C[a, d - 1, end, :]) for a in 1:N, d in r.test]; dro = [P[a, d, length(ratios), je[a, k], s] for a in 1:N, (k, d) in enumerate(r.test)]
                total = dropdims(sum(P[:, r.test, :, :, s], dims = 2), dims = 2); h(M) = 100 * (sum(best) - sum(maximum(M[a, :, :]) for a in 1:N)) / sum(best .- equal); t(x) = (d = x .- wpf; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))))
                @printf("cost %.1f | WPF11 %.1f DLBA %.1f equal-weight DRO %.1f | t WPF11 against DLBA %.1f %.1f, against equal-weight DRO %.1f %.1f | hindsight DLBA %.1f equal-weight DRO %.1f | radius above 0 chosen: DLBA %.1f%%, equal-weight DRO %.1f%%\n", r.costs[s], score(wpf), score(dlba), score(dro), t(dlba)..., t(dro)..., h(total), h(total[:, end:end, :]), 100 * mean(p[2] > 1 for p in picks), 100 * mean(je .> 1))
                one = [100 * (sum(best) - sum(total[:, end, j])) / sum(best .- equal) for j in eachindex(radii)]; label == "first grid" && println("   equal weights with one fixed radius: ", join([@sprintf("%.3g: %.1f", radii[j], one[j]) for j in eachindex(radii)], ", "))
                edge = [argmax(maximum(total[a, :, :], dims = 2)[:, 1]) for a in 1:N]; label == "finer grid" && println("   best weeks of reach (ε/ρ) per product in hindsight, quartiles ", round.(quantile([ratios[e] == 0 ? Inf : 1 / ratios[e] for e in edge], [0.25, 0.5, 0.75]), digits = 1))
        end
end
