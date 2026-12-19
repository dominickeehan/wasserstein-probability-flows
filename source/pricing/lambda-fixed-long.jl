# WPF11 with past λ[t] frozen and one λ for the last x weeks. Each week every recent λ is solved once with the older values frozen and its profit is recorded. The λ with the most
# recorded profit over the last x weeks is used, then the oldest recent week is frozen at that value and the next week joins. An x longer than the data gives the constant λ. ARGS are the supermarket, the products and the values of x. Runs the products with most price changes first.
using Serialization, Printf, Statistics, LinearAlgebra
BLAS.set_num_threads(1); include("refine-functions.jl"); head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
chain = ARGS[1]; products = eval(Meta.parse(ARGS[2])); xs = eval(Meta.parse(ARGS[3])); r = deserialize("temp/bidding/out/price-grids/$chain.jls"); J = r.test; H = size(r.best[1], 2); cost(a, s) = r.costs[s] * r.typical[a]
grid = [1e-3; collect(logrange(1, 1e3, 30)); 1e6]; K = length(grid); mid(u) = (g = findall(>=(maximum(u) - 1e-5), u); g[div(end + 1, 2)])
function roll(a, xs)

        out = zeros(length(xs), H, 3); picks = zeros(Int, length(xs), H, 3); cache = Dict{Tuple{Int, Vector{Int8}}, NTuple{3, Float64}}(); starts = price_runs(r.prices[:, a])[3][2:end]
        runs = [price_runs(r.prices[1:(r.first_week + d - 2), a]) for d in 1:H]; before = [length(q[1]) - 1 for q in runs]
        function outcome(d, frozen, k)

                λ = Int8[frozen[c] == 0 ? k : frozen[c] for c in 1:before[d]]
                return get!(cache, (d, λ)) do
                        T = r.first_week + d - 2; v, n, st = runs[d]; w = zeros(T); w[st] .= varying_WPF(v, n, grid[λ] ./ r.typical[a])[1]; y = r.prices[T + 1, a]
                        ntuple(s -> (z = best_price(view(r.prices, 1:T, a), w, cost(a, s)); z <= y + 1e-9 ? z - cost(a, s) : 0.0), 3)
                end
        end
        for (i, x) in enumerate(xs), s in 1:3
                frozen = zeros(Int8, length(starts)); recorded = zeros(H, K)
                for d in 1:H
                        total = vec(sum(view(recorded, max(1, d - x):(d - 1), :), dims = 1)); pick = mid(total); picks[i, d, s] = pick; for k in 1:K; recorded[d, k] = outcome(d, frozen, k)[s]; end; out[i, d, s] = recorded[d, pick]
                        if d > min(x, first(J) - 1); for c in eachindex(starts); if frozen[c] == 0 && starts[c] <= r.first_week + d - 1 - x; frozen[c] = pick; end; end; end
                end
        end

        return out, picks, length(cache)
end
tasks = sort(vec([(i, l) for i in eachindex(products), l in eachindex(xs)]); by = q -> -length(price_runs(r.prices[:, products[q[1]]])[1])); started = time(); failures[] = 0; P = zeros(length(products), H, length(xs), 3); solves = zeros(Int, length(tasks))
Threads.@threads :greedy for t in eachindex(tasks); i, l = tasks[t]; out, _, solves[t] = roll(products[i], xs[l:l]); P[i, :, l, :] .= out[1, :, :]; end
println(chain, ", ", length(products), " products, ", round(Int, time() - started), " s, solves ", sum(solves), ", failed ", failures[]); serialize("temp/bidding/out/lambda-fixed-long/$chain.jls", (; products, xs, P))
