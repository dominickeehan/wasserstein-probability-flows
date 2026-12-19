# WPF11 with past λ[t] frozen and one λ for the last x weeks. Each week every recent λ is solved once with the older values frozen and its profit is recorded. The λ with the most
# recorded profit over the last x weeks is used, then the oldest recent week is frozen at that value and the next week joins. An x longer than the data gives the constant λ. ARGS are the supermarket, the products and the values of x.
using Serialization, Printf, Statistics, LinearAlgebra
BLAS.set_num_threads(1); include("refine-functions.jl"); head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
chain = ARGS[1]; products = eval(Meta.parse(ARGS[2])); xs = eval(Meta.parse(ARGS[3])); r = deserialize("temp/bidding/out/price-grids/$chain.jls"); J = r.test; H = size(r.best[1], 2); cost(a, s) = r.costs[s] * r.typical[a]
grid = [1e-3; collect(logrange(1, 1e3, 30)); 1e6]; K = length(grid); mid(u) = (g = findall(>=(maximum(u) - 1e-5), u); g[div(end + 1, 2)])
function roll(a)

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
started = time(); failures[] = 0; R = Vector{Any}(undef, length(products)); Threads.@threads :dynamic for i in eachindex(products); R[i] = roll(products[i]); end
println(chain, ", products ", products, ", ", round(Int, time() - started), " s, solves ", sum(q[3] for q in R), ", failed ", failures[]); serialize("temp/bidding/out/lambda-rules/$chain-recorded-$(hash((products, xs))).jls", (; products, xs, R))
for s in 1:3
        B = [x[products, :, :] for x in r.profits[s]]; best = r.best[s][products, J]; equal = Float64.(B[1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); c = tune(B[3], J)
        @printf("cost %.1f | window %.1f smooth %.1f constant λ %.1f", r.costs[s], score(tune(B[1], J)), score(tune(B[2], J)), score(c))
        for (i, x) in enumerate(xs); z = stack([q[1][i, J, s] for q in R]; dims = 1); d = c .- z; moves = mean(q[2][i, j, s] != q[2][i, j - 1, s] for q in R for j in J); @printf(" | x %d: %.1f t %.1f %.1f moves %.0f%%", x, score(z), newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))), 100 * moves); end
        A = stack([permutedims(q[1][:, :, s]) for q in R]; dims = 1); z = tune(A, J); d = c .- z; @printf(" | x tuned: %.1f t %.1f %.1f\n", score(z), newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))
end
