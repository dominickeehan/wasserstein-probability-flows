# DLBA on the products, weeks and tuning of middle.jl. Weights have 24 values of ρ╱ε plus last week's price and equal weights, and
# the radius is 0 or 10^-3 to 10^2 in plain currency (two values a factor of 10). Ties in tuning take the middle radius
# and then the middle ρ╱ε. DLBA at radius 0 only uses the weights.
using Serialization, Printf, Statistics
include("dro-pricing.jl")
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))
mid(g) = g[div(end + 1, 2)]; middle(v) = mid(findall(>=(maximum(v) - 1e-5), v))
middle2(V) = (G = findall(>=(maximum(V) - 1e-5), V); e = mid(sort(unique(g[2] for g in G))); (mid(sort([g[1] for g in G if g[2] == e])), e))
# Every method with 30 values plus its end points (last week's price and equal weights), and DLBA with 30 radii plus 0.
c = ARGS[1]; r = deserialize("temp/bidding/out/equal-lists/$c.jls"); N, H = size(r.best[1]); far = c in ("aeon", "parknshop", "watsons", "jasons") ? 1 : 0
ratios = [1.0; reverse(10 .^ range(-3, log10(0.4), 30)); 0.0]; radii = [0.0; 10 .^ (range(-3, 1, 30) .+ far)]; P = zeros(N, H, 32, 31, 3); W = [[W1_DLBA_weights(r.first_week + d - 2, ρ) for ρ in ratios] for d in 1:H]
Threads.@threads for a in 1:N; for d in 1:H
        T = r.first_week + d - 2; p = r.prices[1:T, a]; v = sort(unique(p)); at = [searchsortedfirst(v, z) for z in p]; truth = r.prices[T + 1, a]
        for (i, w) in enumerate(W[d]); q = zeros(length(v)); for t in 1:T; q[at[t]] += w[t]; end
                for s in 1:3, (j, ε) in enumerate(radii); cost = r.costs[s] * r.typical[a]; x, _ = W1_DRO_price(v, q, ε, cost); x <= truth + 1e-9 && (P[a, d, i, j, s] = x - cost); end; end
end; end
println(c, ", ", N, " products, ", length(r.test), " test weeks, parameters: ", [size(A, 3) for A in r.profits[1]], " DLBA ", size(P)[3:4])
for s in 1:3
        best = r.best[s][:, r.test]; equal = Float64.(r.profits[s][1][:, r.test, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); C = cumsum(P[:, :, :, :, s], dims = 2)
        M = [(A = Float64.(B); S = cumsum(A, dims = 2); [A[a, d, middle(view(S, a, d - 1, :))] for a in 1:N, d in r.test]) for B in r.profits[s]]
        picks = [middle2(C[a, d - 1, :, :]) for a in 1:N, d in r.test]; dlba = [P[a, d, picks[a, k]..., s] for a in 1:N, (k, d) in enumerate(r.test)]; je = [middle(C[a, d - 1, end, :]) for a in 1:N, d in r.test]; dro = [P[a, d, 32, je[a, k], s] for a in 1:N, (k, d) in enumerate(r.test)]
        t(x) = (d = x .- M[3]; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))))
        @printf("cost %.1f | window %.1f smooth %.1f equal-weight DRO %.1f DLBA %.1f WPF11 %.1f | t of WPF11 against window %.1f %.1f, smooth %.1f %.1f, equal-weight DRO %.1f %.1f, DLBA %.1f %.1f | DLBA radius 0 %.1f%%\n", r.costs[s], score(M[1]), score(M[2]), score(dro), score(dlba), score(M[3]), t(M[1])..., t(M[2])..., t(dro)..., t(dlba)..., 100 * mean(p[2] == 1 for p in picks))
end
