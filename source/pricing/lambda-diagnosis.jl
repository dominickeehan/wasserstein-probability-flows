# Why λ[t] did not help, on 10 Woolworths products with 34 to 61 price changes. (1) How often the new-price rule changes the price charged at the same λ. (2) The most that any λ[t] could gain, choosing
# the multiplier of every price change (0.01, 0.1, 1 or 10, fixed once it happens) in hindsight. (3) Which changes the hindsight choice makes cheap.
using Serialization, Printf, Statistics
include("refine-functions.jl")
r = deserialize("temp/bidding/out/price-grids/woolworths.jls"); grid = collect(logrange(1, 1e3, 30)); J = r.test; products = [1, 2, 4, 8, 14, 16, 18, 21, 22, 26]; p̄(a) = r.typical[a]; cost(a, s) = r.costs[s] * r.typical[a]; mid(u) = (g = findall(>=(maximum(u) - 1e-5), u); g[div(end + 1, 2)])
won(x, a, t, s) = x <= r.prices[t, a] + 1e-9 ? x - cost(a, s) : 0.0
function charged(a, d, λs, s); T = r.first_week + d - 2; p = r.prices[1:T, a]; v, n, st = price_runs(p); w = zeros(T); w[st] .= varying_WPF(v, n, λs(v, st))[1]; return best_price(p, w, cost(a, s)); end
new(v) = [v[j + 1] in view(v, 1:j) ? 1.0 : 0.1 for j in 1:(length(v) - 1)]
differ = zeros(3, 4); rows = Vector{Any}(undef, 30)
Threads.@threads :dynamic for a in products
        v, n, st = price_runs(r.prices[:, a]); changes = st[2:end]; out = []
        for s in 1:3
                B = Float64.(r.profits[s][3][a, :, :]); clair, equal = sum(r.best[s][a, J]), sum(Float64.(r.profits[s][1][a, J, end])); tuned = sum(B[d, mid(vec(sum(B[1:(d - 1), :], dims = 1)))] for d in J)
                totals = vec(sum(B[J, 2:31], dims = 1)); k = mid(totals); λ0 = grid[k] / p̄(a); constant = totals[k]
                # Prices charged with and without the new-price rule at the best constant λ.
                x = [charged(a, d, (v, st) -> fill(λ0, length(v) - 1), s) for d in J]; y = [charged(a, d, (v, st) -> λ0 .* new(v), s) for d in J]; diff = [i for i in eachindex(J) if x[i] != y[i]]; gains = [won(y[i], a, r.first_week + J[i] - 1, s) - won(x[i], a, r.first_week + J[i] - 1, s) for i in diff]
                # Hindsight multipliers, one price change at a time from the first to the last.
                m = ones(length(changes)); profit = [won(x[i], a, r.first_week + J[i] - 1, s) for i in eachindex(J)]
                for c in eachindex(changes)
                        affected = [i for i in eachindex(J) if r.first_week + J[i] - 2 >= changes[c]]; isempty(affected) && continue; best, keep = sum(profit[affected]), 1.0; kept = profit[affected]
                        for θ in (0.1, 0.01, 10.0); m[c] = θ; z = [won(charged(a, J[i], (v, st) -> λ0 .* m[1:(length(v) - 1)], s), a, r.first_week + J[i] - 1, s) for i in affected]; if sum(z) > best + 1e-6; best, keep, kept = sum(z), θ, z; end; end
                        m[c] = keep; profit[affected] .= kept
                end
                push!(out, (; a, s, changes = length(changes), clair, equal, tuned, constant, hind = sum(profit), differ = length(diff), better = count(>(1e-9), gains), worse = count(<(-1e-9), gains), gain = sum(gains; init = 0.0), m, at = changes, v, n))
        end
        rows[a] = out
end
R = reduce(vcat, rows[products]); score(x, e) = 100 * sum(q.clair - getfield(q, x) for q in e) / sum(q.clair - q.equal for q in e)
println("price changes per product ", [q.changes for q in R if q.s == 1], ", prices per product ", [length(unique(q.v)) for q in R if q.s == 1])
for s in 1:3; e = [q for q in R if q.s == s]; @printf("cost %.1f | tuned λ %.1f, best constant λ in hindsight %.1f, best λ[t] in hindsight %.1f | new-price rule changes the price in %d of %d weeks, better %d, worse %d, gain %.1f points\n", r.costs[s], score(:tuned, e), score(:constant, e), score(:hind, e), sum(q.differ for q in e), 10 * length(J), sum(q.better for q in e), sum(q.worse for q in e), 100 * sum(q.gain for q in e) / sum(q.clair - q.equal for q in e)); end
# Features of the price changes that get each multiplier.
F = [(; θ = q.m[c], new = !(q.v[c + 1] in q.v[1:c]), up = q.v[c + 1] > q.v[c], stays = q.n[c + 1] >= 4, size = abs(q.v[c + 1] - q.v[c]) / p̄(q.a), highest = q.v[c + 1] > maximum(q.v[max(1, c - 5):c]), before = q.n[c]) for q in R for c in eachindex(q.m)]
for θ in (0.01, 0.1, 1.0, 10.0); g = [f for f in F if f.θ == θ]; isempty(g) || @printf("multiplier %5.2f: %4d changes | never seen before %.0f%%, upward %.0f%%, lasts 4 weeks or more %.0f%%, above last 6 prices %.0f%%, size %.2f of the price\n", θ, length(g), 100 * mean(f.new for f in g), 100 * mean(f.up for f in g), 100 * mean(f.stays for f in g), 100 * mean(f.highest for f in g), mean(f.size for f in g)); end
serialize("temp/bidding/out/lambda-diagnosis.jls", R)
