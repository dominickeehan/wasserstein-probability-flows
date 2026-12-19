# New methods on the 30 products, weeks and costs of price-grids.jl for the supermarket ARGS[1]. ARGS[2] lists the parts to run (22, dlba, simple, vary, tuned).
# Saves the profit of every product, week, parameter and cost. Grids are over the product's price p, as in price-grids.jl.
using Serialization, Printf, Statistics
include("refine-functions.jl")
chain, parts = ARGS[1], split(ARGS[2], ","); r = deserialize("temp/bidding/out/price-grids/$chain.jls"); N, H = size(r.best[1]); K = 30; file = "temp/bidding/out/refine/$chain.jls"; out = isfile(file) ? deserialize(file) : Dict{String, Any}()
grid = collect(logrange(1, 1e3, K)); grid22 = collect(logrange(parse.(Float64, split(get(ENV, "RANGE22", "1,1e5"), ","))..., K)); radii = [0.0; collect(logrange(1e-3, 1, K))]; ratios = [reverse(collect(logrange(1e-3, 1, K))); 0.0]; L = 13; NV = chain in ("coles", "aeon", "watsons") ? 10 : N
cost(a, s) = r.costs[s] * r.typical[a]; won(x, a, t, s) = x <= r.prices[t, a] + 1e-9 ? x - cost(a, s) : 0.0
function each(f, name; n = N); started = time(); failures[] = 0; failed_runs[] = 0; Threads.@threads :dynamic for a in 1:n; f(a); end; println(chain, " ", name, " ", round(time() - started, digits = 1), " s, failed solves ", failures[] + failed_runs[]); flush(stdout); end

if "22" in parts
        n22 = 10; P = zeros(Float32, n22, H, K, 3)
        each("WPF22"; n = n22) do a; for d in 1:H; T = r.first_week + d - 2; p = r.prices[1:T, a]; C = [i == j ? 0.0 : (p[i] - p[j])^2 / abs(i - j) / r.typical[a]^2 for i in 1:T, j in 1:T]
                same = all(==(p[1]), p); for k in 1:K; w = same ? fill(1 / T, T) : run_weights(C, grid22[k], ones(T)); for s in 1:3; P[a, d, k, s] = won(best_price(p, w, cost(a, s)), a, T + 1, s); end; end; end; end
        out["WPF22"] = P; out["grid22"] = grid22
end
if "dlba" in parts
        P = zeros(Float32, N, H, length(ratios), length(radii), 3); W = [[W2_DLBA_weights(r.first_week + d - 2, ρ) for ρ in ratios] for d in 1:H]
        each("DLBA W2") do a; for d in 1:H; T = r.first_week + d - 2; p = r.prices[1:T, a]; v = sort(unique(p)); at = [searchsortedfirst(v, z) for z in p]
                for (i, w) in enumerate(W[d]); q = zeros(length(v)); for t in 1:T; q[at[t]] += w[t]; end; for (j, ε) in enumerate(radii), s in 1:3; P[a, d, i, j, s] = won(W2_DRO_price(v, q, ε * r.typical[a], cost(a, s))[1], a, T + 1, s); end; end; end; end
        out["DLBA"] = P
end
if "simple" in parts
        # Charges the most common of the last s prices if that covers the cost. Similar weeks use the bandwidths 0, 0.001 p to p, and equal weights.
        P = zeros(Float32, N, H, length(r.few), 3); Q = zeros(Float32, N, H, K + 2, 3)
        each("simple") do a; for d in 1:H; T = r.first_week + d - 2; p = r.prices[1:T, a]; for (k, n) in enumerate(r.few), s in 1:3; x = common_price(p, n); P[a, d, k, s] = x > cost(a, s) ? won(x, a, T + 1, s) : 0.0; end
                for (k, h) in enumerate([0.0; radii[2:end]; Inf]), s in 1:3; w = h == Inf ? fill(1 / T, T) : similar_weights(p, h * r.typical[a]); Q[a, d, k, s] = won(best_price(p, w, cost(a, s)), a, T + 1, s); end; end; end
        out["common"] = P; out["similar"] = Q
end
if "vary" in parts
        # A fits every λ[t] each week, B fits those of the last L weeks and keeps older ones, D has a tenth of λ at changes to a price never seen before.
        A, B, D = (zeros(Float32, NV, H, K, 3) for _ in 1:3)
        each("varying λ"; n = NV) do a; kept = fill(NaN, r.W, K)
                for d in 1:H; T = r.first_week + d - 2; p = r.prices[1:T, a]; v, n, starts = price_runs(p); R = length(v); spread(e) = (w = zeros(T); w[starts] .= e; w); weeks = starts[2:end]
                        for k in 1:K; λ0 = grid[k] / r.typical[a]; const_λ = fill(λ0, R - 1)
                                wA, _ = fitted_WPF(v, n, λ0, const_λ, trues(R - 1)); old = kept[weeks, k]; open = isnan.(old) .| (weeks .> T - L); old[open] .= λ0; wB, new = fitted_WPF(v, n, λ0, old, open); kept[weeks, k] .= new
                                wD, _ = varying_WPF(v, n, [v[j + 1] in view(v, 1:j) ? λ0 : λ0 / 10 for j in 1:(R - 1)])
                                for s in 1:3, (P, w) in ((A, wA), (B, wB), (D, wD)); P[a, d, k, s] = won(best_price(p, spread(w), cost(a, s)), a, T + 1, s); end; end; end; end
        out["A"] = A; out["B"] = B; out["D"] = D
end
if "tuned" in parts
        # The penalty of the last L weeks is the tuned one. Each week's penalty is frozen at the value tuned when it leaves the last L weeks, starting with the first test week.
        middle(u) = (g = findall(>=(maximum(u) - 1e-5), u); g[div(end + 1, 2)]); V = zeros(Float32, NV, H, 3); test = first(r.test)
        each("tuned and frozen λ"; n = NV) do a; for s in 1:3; total = vec(sum(Float64.(r.profits[s][3][a, 1:(test - 1), :]), dims = 1)); frozen = fill(NaN, r.W)
                for d in r.test; T = r.first_week + d - 2; p = r.prices[1:T, a]; v, n, starts = price_runs(p); weeks = starts[2:end]; spread(e) = (w = zeros(T); w[starts] .= e; w); values = [1e-3; grid; 1e6] ./ r.typical[a]; pick = middle(total)
                        for w in weeks; if w <= T - L && isnan(frozen[w]); frozen[w] = values[pick]; end; end
                        got = zeros(K + 2); for k in 1:(K + 2); w = k == 1 ? [zeros(T - 1); 1.0] : spread(varying_WPF(v, n, [isnan(frozen[w]) ? values[k] : frozen[w] for w in weeks])[1]); got[k] = won(best_price(p, w, cost(a, s)), a, T + 1, s); end
                        V[a, d, s] = got[pick]; total .+= got; end; end; end
        out["tuned"] = V
end
serialize(file, out)
