# WPF11 with λ[k] set by how long the price after change k has lasted so far. The λ of the latest change is updated every week and stays fixed once the price changes again.
# ARGS are the supermarket, the products and the rules. Profits of every λ are saved, and each rule tunes λ in the same way as the constant one.
using Serialization, Printf, Statistics
include("refine-functions.jl"); head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
chain = ARGS[1]; products = eval(Meta.parse(ARGS[2])); names = split(ARGS[3], ","); r = deserialize("temp/bidding/out/price-grids/$chain.jls"); grid = collect(logrange(1, 1e3, 30)); J = r.test; H = size(r.best[1], 2); cost(a, s) = r.costs[s] * r.typical[a]
# Multipliers of λ for runs with values v and lengths n (the last one so far).
function multipliers(v, n, rule)

        R = length(v); if R == 1; return Float64[]; end
        rule == "length" && return 1 ./ n[2:end]
        rule == "relative" && return [min(1.0, mean(view(n, 1:k)) / n[k + 1]) for k in 1:(R - 1)]
        rule == "four" && return [n[k + 1] >= 4 ? 0.1 : 1.0 for k in 1:(R - 1)]
        rule == "fourup" && return [n[k + 1] >= 4 && v[k + 1] > v[k] ? 0.1 : 1.0 for k in 1:(R - 1)]
        rule == "longest" && return [n[k + 1] > maximum(view(n, 1:k)) ? 0.1 : 1.0 for k in 1:(R - 1)]
        error(rule)
end
P = Dict(x => zeros(Float32, length(products), H, 30, 3) for x in names); failures[] = 0; started = time()
Threads.@threads :dynamic for (i, d) in vec([(i, d) for i in eachindex(products), d in H:-1:1])
        a = products[i]; T = r.first_week + d - 2; p = r.prices[1:T, a]; v, n, st = price_runs(p); w = zeros(T)
        for x in names; m = multipliers(v, n, x); for k in 1:30; w[st] .= varying_WPF(v, n, grid[k] / r.typical[a] .* m)[1]; for s in 1:3; z = best_price(p, w, cost(a, s)); P[x][i, d, k, s] = z <= r.prices[T + 1, a] + 1e-9 ? z - cost(a, s) : 0.0; end; end; end
end
println(chain, ", ", length(products), " products, ", round(Int, time() - started), " s, failed solves ", failures[]); serialize("temp/bidding/out/lambda-rules/$chain-$(hash((products, names))).jls", (; products, names, P))
for s in 1:3
        B = [x[products, :, :] for x in r.profits[s]]; best = r.best[s][products, J]; equal = Float64.(B[1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); hind(A) = 100 * (sum(best) - sum(maximum(sum(Float64.(A[a, J, :]), dims = 1)) for a in axes(A, 1))) / sum(best .- equal)
        V = [cat(B[3][:, :, 1:1], P[x][:, :, :, s], B[3][:, :, end:end]; dims = 3) for x in names]; c = tune(B[3], J); @printf("cost %.1f | window %.1f smooth %.1f constant λ %.1f (hindsight %.1f)", r.costs[s], score(tune(B[1], J)), score(tune(B[2], J)), score(c), hind(B[3]))
        for (x, A) in zip(names, V); z = tune(A, J); d = c .- z; @printf(" | %s %.1f (%.1f) t %.1f %.1f", x, score(z), hind(A), newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); end; println()
end
