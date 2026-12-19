# WPF11 whose λ[k] for recent price changes are fitted to the predictions made since each change and then frozen. Every change within the last 13 weeks has a multiplier of 0.1, 1 or 10. Each week all three
# are scored on the next price, with the other multipliers as they are, and the best total so far is used (1 in a tie). Scores are the energy score of the price, or the profit over the three costs.
using Serialization, Printf, Statistics
include("refine-functions.jl"); head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
chain = ARGS[1]; products = eval(Meta.parse(ARGS[2])); names = ["energy", "profit"]; r = deserialize("temp/bidding/out/price-grids/$chain.jls"); grid = collect(logrange(1, 1e3, 30)); J = r.test; H = size(r.best[1], 2); cost(a, s) = r.costs[s] * r.typical[a]; θs = (1.0, 0.1, 10.0)
energy(v, e, y) = sum(e[i] * abs(v[i] - y) for i in eachindex(v)) - 0.5 * sum(e[i] * e[j] * abs(v[i] - v[j]) for i in eachindex(v), j in eachindex(v))
function path(a, λ0, name)

        out = zeros(Float32, H, 3); C = length(price_runs(r.prices[:, a])[1]); m = ones(C); loss = zeros(C, 3); moved = 0
        for d in 1:H
                T = r.first_week + d - 2; v, n, st = price_runs(r.prices[1:T, a]); R = length(v); y = r.prices[T + 1, a]; w = zeros(T); got = zeros(3)
                function outcome(μ); e = varying_WPF(v, n, λ0 .* μ)[1]; w .= 0; w[st] .= e; for s in 1:3; z = best_price(r.prices[1:T, a], w, cost(a, s)); got[s] = z <= y + 1e-9 ? z - cost(a, s) : 0.0; end; return name == "energy" ? energy(v, e, y) : -sum(got); end
                now = outcome(m[1:(R - 1)]); out[d, :] .= got
                for k in 1:(R - 1); st[k + 1] > T - 13 || continue; for (q, θ) in enumerate(θs); μ = m[1:(R - 1)]; loss[k, q] += θ == μ[k] ? now : (μ[k] = θ; outcome(μ)); end; end
                for k in 1:(R - 1); st[k + 1] > T - 13 || continue; m[k] = minimum(loss[k, 2:3]) < loss[k, 1] - 1e-9 ? θs[1 + argmin(loss[k, 2:3])] : 1.0; end
        end

        return out, mean(m .!= 1)
end
tasks = vec([(i, k, x) for k in 1:30, x in 1:2, i in eachindex(products)]); P = [zeros(Float32, length(products), H, 30, 3) for _ in 1:2]; changed = zeros(length(tasks)); started = time(); failures[] = 0
Threads.@threads :dynamic for t in eachindex(tasks); i, k, x = tasks[t]; a = products[i]; P[x][i, :, k, :], changed[t] = path(a, grid[k] / r.typical[a], names[x]); end
println(chain, ", ", length(products), " products, ", round(Int, time() - started), " s, failed solves ", failures[], ", share of changes with a multiplier other than 1: ", [round(mean(changed[t] for t in eachindex(tasks) if tasks[t][3] == x), digits = 2) for x in 1:2]); serialize("temp/bidding/out/lambda-rules/$chain-fitted-$(hash(products)).jls", (; products, names, P))
for s in 1:3
        B = [x[products, :, :] for x in r.profits[s]]; best = r.best[s][products, J]; equal = Float64.(B[1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); hind(A) = 100 * (sum(best) - sum(maximum(sum(Float64.(A[a, J, :]), dims = 1)) for a in axes(A, 1))) / sum(best .- equal); c = tune(B[3], J)
        @printf("cost %.1f | window %.1f smooth %.1f constant λ %.1f (hindsight %.1f)", r.costs[s], score(tune(B[1], J)), score(tune(B[2], J)), score(c), hind(B[3]))
        for x in 1:2; A = cat(B[3][:, :, 1:1], P[x][:, :, :, s], B[3][:, :, end:end]; dims = 3); z = tune(A, J); d = c .- z; @printf(" | fitted to %s %.1f (%.1f) t %.1f %.1f", names[x], score(z), hind(A), newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); end; println()
end
