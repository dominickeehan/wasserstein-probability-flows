using Serialization, Statistics, LinearAlgebra, Printf
include("refine-functions.jl")
include("ipopt-WPF.jl")

# Products of one supermarket for the example figure of notes/pricing-subsection.tex. For each product
# with 4 to 15 distinct prices and at least 4 in the last 26 weeks, the test scores of windowing, smoothing and WPF11 at cost 0.5 p (as in
# pricing-example.jl) and the spread of the WPF11 distribution at the end of the data, with λ tuned on
# every decision. ARGS are the supermarket and optionally the number of products to scan.
BLAS.set_num_threads(1)
chain = ARGS[1]
s = 2



# Weekly prices over the last W weeks, with W the shortest series at this supermarket.
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list)
first_week = ceil(Int, 0.25W) + 1
H = W - first_week + 1
test = (ceil(Int, 0.5W) + 2 - first_week):H
rows = [i for i in eachindex(list) if 4 <= length(unique(list[i][(end - W + 1):end])) <= 15 && length(unique(list[i][(end - 25):end])) >= 4]
rows = length(ARGS) >= 2 ? rows[1:min(end, parse(Int, ARGS[2]))] : rows
shares = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]
windows = unique(ceil.(Int, logrange(1, W, 30)))
WPF11_grid = collect(logrange(1, 1e3, 30))
middle(g) = g[div(end + 1, 2)]
best_one(profit_so_far) = middle(findall(>=(maximum(profit_so_far) - 1e-5), profit_so_far))

# WPF11 weights of every week, as in pricing-example.jl.
function WPF11_weights(p, k, typical)

        T = length(p); if k == 1; return [t == T ? 1.0 : 0.0 for t in 1:T]; end; if k == 32; return fill(1 / T, T); end
        v, n, starts = price_runs(p)
        if length(v) == 1; return [t == T ? 1.0 : 0.0 for t in 1:T]; end
        D = [abs(v[a] - v[b]) for a in eachindex(v), b in eachindex(v)] .* (WPF11_grid[k - 1] / typical)
        m = maximum(n); e = nothing
        for ρ in (1e-10, 1e-7), tolerance in (1e-10, 1e-8, 1e-6)
                try; e = counted_WPF(D, 1 / m, n ./ m; tolerance = tolerance, ρ = ρ)[2]; e = max.(e, 0.0) ./ sum(max.(e, 0.0)); break; catch; end
        end
        if e === nothing; e = Ipopt_counted_WPF(D, 1 / m, n ./ m); end
        w = zeros(T); w[[starts[2:end] .- 1; T]] .= e

        return w
end



# Scores and spread of the WPF11 distribution of each product.
results = Vector{Any}(undef, length(rows))
started = time()
Threads.@threads :greedy for j in eachindex(rows)

        prices = list[rows[j]][(end - W + 1):end]
        typical = median(prices[1:(first_week - 1)])
        c = [0.3, 0.5, 0.7][s] * typical
        profit(w, y) = (x = best_price(prices[1:length(w)], w, c); x <= y + 1e-9 ? x - c : 0.0)
        WPF, smoothing, windowing, clairvoyant = zeros(H, 32), zeros(H, length(shares)), zeros(H, length(windows)), zeros(H)
        for d in 1:H

                T = first_week + d - 2; y = prices[T + 1]; clairvoyant[d] = max(y - c, 0.0)
                for k in 1:32; WPF[d, k] = profit(WPF11_weights(prices[1:T], k, typical), y); end
                for (k, α) in enumerate(shares); w = α == 1 ? [t == T ? 1.0 : 0.0 for t in 1:T] : [(1 - α)^(T - t) for t in 1:T]; smoothing[d, k] = profit(w ./ sum(w), y); end
                for (k, n) in enumerate(windows); w = [t > T - n ? 1.0 : 0.0 for t in 1:T]; windowing[d, k] = profit(w ./ sum(w), y); end

        end
        tuned(G) = (so_far = cumsum(G, dims = 1); [G[d, best_one(so_far[d - 1, :])] for d in test])
        score(z) = 100 * sum(clairvoyant[test] .- z) / sum(clairvoyant[test] .- WPF[test, 32])

        # Probability of each price at the end of the data, for WPF11 and SAA.
        k = best_one(vec(sum(WPF, dims = 1)))
        w = WPF11_weights(prices, k, typical)
        levels = sort(unique(prices))
        q = [sum(w[prices .== v]) for v in levels]
        q_SAA = [count(==(v), prices) / W for v in levels]
        results[j] = (; row = rows[j], name = split(lines[rows[j]], '\t')[1], typical, levels, q, q_SAA, k,
                       window = score(tuned(windowing)), smooth = score(tuned(smoothing)), WPF11 = score(tuned(WPF)),
                       support = count(>(0.02), q), effective = 1 / sum(abs2, q), largest = maximum(q),
                       price_WPF = best_price(prices, w, c), price_SAA = best_price(prices, fill(1 / W, W), c))

end
println(chain, ", ", length(rows), " products, ", round(Int, time() - started), " s")
serialize("temp/bidding/out/example-scan-$chain.jls", results)

# Products where WPF11 beats windowing and smoothing, by the effective number of prices at the end.
for r in sort([r for r in results if r.WPF11 < min(r.window, r.smooth)], by = r -> -r.effective)[1:min(end, 25)]
        @printf("%-60s scores %5.1f %5.1f %5.1f | support %d, effective %.1f, largest %.2f | price WPF %.2f SAA %.2f\n", first(r.name, 60), r.window, r.smooth, r.WPF11, r.support, r.effective, r.largest, r.price_WPF, r.price_SAA)
end
