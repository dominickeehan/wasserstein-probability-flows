# Windowing, smoothing, constant λ and the rule that divides λ[t] by 3 at price rises, solved from the raw weekly prices for products that no λ[t] rule has used. Same weeks, costs, grids and tuning as price-grids.jl.
# ARGS are the supermarket and the positions in its random product list (1:30 repeats the saved products as a check).
using Serialization, Printf, Statistics, LinearAlgebra
BLAS.set_num_threads(1); include("refine-functions.jl")
chain, range = ARGS[1], eval(Meta.parse(ARGS[2])); list = [parse.(Float64, split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$chain.tsv")]; W = minimum(length, list); X = reduce(hcat, [p[(end - W + 1):end] for p in list]); first_week = ceil(Int, 0.25W) + 1
chosen = deserialize("temp/bidding/out/hundred-$chain.jls").thirty[range]; prices = X[:, chosen]; typical = vec(median(prices[1:(first_week - 1), :], dims = 1)); N = length(chosen); H = W - first_week + 1; costs = [0.3, 0.5, 0.7]; test = (ceil(Int, 0.5 * W) + 2 - first_week):H
few = unique(ceil.(Int, logrange(1, W, 30))); shares = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]; grid = collect(logrange(1, 1e3, 30)); sizes = [length(few), length(shares), 32, 32]
P = [zeros(Float32, N, H, n, 3) for n in sizes]; best = zeros(N, H, 3); failures[] = 0; started = time()
Threads.@threads :greedy for (i, d) in sort(vec([(i, d) for i in 1:N, d in 1:H]); by = q -> -q[2])
        T = first_week + d - 2; p = prices[1:T, i]; y = prices[T + 1, i]; won(w, s) = (c = costs[s] * typical[i]; z = best_price(p, w, c); z <= y + 1e-9 ? z - c : 0.0); for s in 1:3; best[i, d, s] = max(y - costs[s] * typical[i], 0.0); end
        function put(m, k, w); w = w ./ sum(w); for s in 1:3; P[m][i, d, k, s] = won(w, s); end; end
        for (k, n) in enumerate(few); put(1, k, [t > T - n ? 1.0 : 0.0 for t in 1:T]); end; for (k, α) in enumerate(shares); put(2, k, α == 1 ? [t == T ? 1.0 : 0.0 for t in 1:T] : [(1 - α)^(T - t) for t in 1:T]); end
        v, n, st = price_runs(p); rise = [v[j + 1] > v[j] ? 1 / 3 : 1.0 for j in 1:(length(v) - 1)]; w = zeros(T)
        for m in 3:4; put(m, 1, [t == T ? 1.0 : 0.0 for t in 1:T]); put(m, 32, ones(T)); for k in 1:30; w .= 0; w[st] .= varying_WPF(v, n, grid[k] / typical[i] .* (m == 3 ? ones(length(rise)) : rise))[1]; put(m, k + 1, w); end; end
end
println(chain, " ", range, ", ", round(Int, time() - started), " s, failed ", failures[]); flush(stdout)
if range == 1:30
        r = deserialize("temp/bidding/out/price-grids/$chain.jls"); println("   largest difference from the saved profits: clairvoyant ", maximum(maximum(abs.(best[:, :, s] .- r.best[s])) for s in 1:3), ", share of differing profits ", [round(mean(abs.(P[m][:, :, :, s] .- r.profits[s][m]) .> 1e-4), sigdigits = 2) for m in 1:3, s in 1:3])
else; serialize("temp/bidding/out/lambda-fresh/$chain.jls", (; chosen, test, costs, best, P, prices, typical)); end
