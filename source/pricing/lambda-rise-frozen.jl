# The rule that divides λ[t] by 3 at price rises, with past λ[t] also frozen. λ is the one with the most profit so far, the last 13 weeks use the current one and older weeks keep theirs. Freezing starts with the first test week.
using Serialization, Printf, Statistics, LinearAlgebra
BLAS.set_num_threads(1); include("refine-functions.jl"); head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
quick = ["hofer", "sparSi", "galleria", "walmart", "tandt", "loblaws", "nofrills", "metro", "voila", "saveonfoods"]; slow = ["woolworths", "coles", "watsons", "aeon", "spar", "parknshop", "billa", "jasons"]; grid = [1e-3; collect(logrange(1, 1e3, 30)); 1e6]; costs = [0.3, 0.5, 0.7]
function load(c, group)

        if group == "new"; o = deserialize("temp/bidding/out/lambda-fresh/$c.jls"); return (; J = o.test, prices = o.prices, typical = o.typical, best = [o.best[:, :, s] for s in 1:3], constant = [Float64.(o.P[3][:, :, :, s]) for s in 1:3], rule = [Float64.(o.P[4][:, :, :, s]) for s in 1:3], equal = [Float64.(o.P[1][:, :, end, s]) for s in 1:3]); end
        r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/lambda-state/$c$(c in slow ? "-other" : "").jls"); l = findfirst(==("up3"), o.rules); B = [Float64.(r.profits[s][3]) for s in 1:3]
        return (; J = r.test, prices = r.prices, typical = r.typical, best = r.best, constant = B, rule = [cat(B[s][:, :, 1:1], Float64.(o.P[:, :, :, s, l]), B[s][:, :, end:end]; dims = 3) for s in 1:3], equal = [Float64.(r.profits[s][1][:, :, end]) for s in 1:3])
end
failures[] = 0; started = time()
for (name, list, group) in (("used to choose the rule", quick, "old"), ("8 other supermarkets", slow, "old"), ("700 new products", quick, "new"))
        G = [zeros(0, 3) for _ in 1:3]; tally = [[0, 0, 0] for _ in 1:3]; better, worse = zeros(Int, 3), zeros(Int, 3)
        for c in list
                q = load(c, group); N, H = size(q.best[1]); first_week = size(q.prices, 1) - H + 1; J = q.J; Z = zeros(N, H, 3)
                Threads.@threads :greedy for i in sort(1:N; by = i -> -length(price_runs(q.prices[:, i])[1])); for s in 1:3
                        past = cumsum(q.rule[s][i, :, :], dims = 1); frozen = zeros(Int, H + first_week); cost = costs[s] * q.typical[i]
                        for d in J
                                pick = middle(past[d - 1, :]); T = first_week + d - 2; p = q.prices[1:T, i]; v, n, st = price_runs(p); for t in 2:(T - 13); frozen[t] == 0 && (frozen[t] = pick); end
                                w = zeros(T); w[st] .= varying_WPF(v, n, [grid[frozen[st[j]] == 0 ? pick : frozen[st[j]]] / q.typical[i] * (v[j] > v[j - 1] ? 1 / 3 : 1.0) for j in 2:length(v)])[1]; z = best_price(p, w, cost); Z[i, d, s] = z <= q.prices[T + 1, i] + 1e-9 ? z - cost : 0.0
                        end; end; end
                for s in 1:3
                        best, equal = q.best[s][:, J], q.equal[s][:, J]; score(x) = 100 * sum(best .- x) / sum(best .- equal); a, b, z = tune(q.constant[s], J), tune(q.rule[s], J), Z[:, J, s]; G[s] = [G[s]; score(a) score(b) score(z)]
                        d = a .- z; d[abs.(d) .< 1e-4] .= 0; t = all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); tally[s][maximum(t) <= -2 ? 1 : minimum(t) >= 2 ? 3 : 2] += 1; g = vec(sum(d, dims = 2)); better[s] += count(<(-1e-4), g); worse[s] += count(>(1e-4), g)
                end
        end
        for s in 1:3; d = G[s][:, 3] .- G[s][:, 1]; @printf("%-24s cost %.1f constant %.1f rule %.1f rule and frozen %.1f | gap to constant %+.2f (t %.1f) lower at %d higher at %d of %d, clearly ahead level behind %s, products better %d worse %d\n", name, costs[s], mean(G[s], dims = 1)..., mean(d), mean(d) / (std(d) / sqrt(length(d))), count(d .< -0.05), count(d .> 0.05), length(d), tally[s], better[s], worse[s]); end; flush(stdout)
end
println(round(Int, time() - started), " s, failed ", failures[])
