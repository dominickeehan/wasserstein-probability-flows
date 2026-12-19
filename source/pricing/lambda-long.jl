# WPF11 with past λ[t] frozen and one λ for the last x weeks, tuned on the recorded profit of the last y weeks. Freezing starts with the first test week, so the weeks before it use the saved profits of the constant λ.
# Each week every recent λ is solved once, the one with the most profit over the last y weeks is used, and the oldest recent week is then frozen at it. ARGS are the supermarket, the products and the pairs (x, y).
using Serialization, Printf, Statistics, LinearAlgebra
BLAS.set_num_threads(1); include("refine-functions.jl"); head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
chain = ARGS[1]; products = eval(Meta.parse(ARGS[2])); pairs_xy = eval(Meta.parse(ARGS[3])); r = deserialize("temp/bidding/out/price-grids/$chain.jls"); J = r.test; H = size(r.best[1], 2); cost(a, s) = r.costs[s] * r.typical[a]
grid = [1e-3; collect(logrange(1, 1e3, 30)); 1e6]; K = length(grid)
function roll(a)

        out = zeros(H, length(pairs_xy), 3); cache = Dict{Tuple{Int, Vector{Int8}}, NTuple{3, Float64}}(); starts = price_runs(r.prices[:, a])[3][2:end]; runs = Dict(d => price_runs(r.prices[1:(r.first_week + d - 2), a]) for d in J)
        function outcome(d, frozen, k)

                v, n, st = runs[d]; λ = Int8[frozen[c] == 0 ? k : frozen[c] for c in 1:(length(v) - 1)]
                return get!(cache, (d, λ)) do
                        T = r.first_week + d - 2; w = zeros(T); w[st] .= varying_WPF(v, n, grid[λ] ./ r.typical[a])[1]; y = r.prices[T + 1, a]
                        ntuple(s -> (z = best_price(view(r.prices, 1:T, a), w, cost(a, s)); z <= y + 1e-9 ? z - cost(a, s) : 0.0), 3)
                end
        end
        for (l, (x, y)) in enumerate(pairs_xy), s in 1:3
                frozen = zeros(Int8, length(starts)); recorded = Float64.(r.profits[s][3][a, :, :])
                for d in J
                        pick = middle(vec(sum(view(recorded, max(1, d - y):(d - 1), :), dims = 1))); for k in 1:K; recorded[d, k] = outcome(d, frozen, k)[s]; end; out[d, l, s] = recorded[d, pick]
                        for c in eachindex(starts); if frozen[c] == 0 && starts[c] <= r.first_week + d - 1 - x; frozen[c] = pick; end; end
                end
        end

        return out, length(cache)
end
order = sort(collect(eachindex(products)); by = i -> -length(price_runs(r.prices[:, products[i]])[1])); started = time(); failures[] = 0; P = zeros(length(products), H, length(pairs_xy), 3); solves = zeros(Int, length(products))
Threads.@threads :greedy for i in order; P[i, :, :, :], solves[i] = roll(products[i]); end
println(chain, ", ", length(products), " products, ", round(Int, time() - started), " s, solves ", sum(solves), ", failed ", failures[]); flush(stdout); serialize("temp/bidding/out/lambda-long/$chain$(get(ENV, "TAG", "")).jls", (; products, pairs_xy, P))
