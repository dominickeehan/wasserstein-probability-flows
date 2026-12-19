using Serialization, Statistics, LinearAlgebra, Dates, Printf
include("refine-functions.jl")
include("ipopt-WPF.jl")

# Weekly prices of one product up to its last test week and the WPF weights it uses at each test week
# to price the next week, with λ tuned as in every-product.jl at the middle cost, for the
# plot-pricing-example.jl script. ARGS are the supermarket, the product id, the Saturday of its last
# week and the test weeks, such as nofrills NoFrills21357044_C06 2026-12-12 79 83 87 91.
BLAS.set_num_threads(1)
chain, product, last_week = ARGS[1], ARGS[2], Date(ARGS[3])
decisions = parse.(Int, ARGS[4:end]); now = maximum(decisions)
s = 2 # Unit cost 0.5 p.



# Weekly prices over the last W weeks, with W the shortest series at this supermarket.
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list)
row = only(i for (i, line) in enumerate(lines) if first(split(line)) == product)
name = split(lines[row], '\t')[1]
prices = list[row][(end - W + 1):end]
weeks = [last_week - Week(W - t) for t in 1:W]

# Same split, unit costs, grids and tuning as every-product.jl.
first_week = ceil(Int, 0.25W) + 1
H = W - first_week + 1
test = (ceil(Int, 0.5W) + 2 - first_week):H
typical = median(prices[1:(first_week - 1)])
c = [0.3, 0.5, 0.7][s] * typical
shares = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]
WPF11_grid = collect(logrange(1, 1e3, 30))
middle(g) = g[div(end + 1, 2)]
best_one(profit_so_far) = middle(findall(>=(maximum(profit_so_far) - 1e-5), profit_so_far))

# WPF11 weights of every week, on the runs of equal prices as in every-product.jl. Each run's weight
# goes on its last week, where the WPF problem on the weeks themselves puts it (a run's earlier weeks
# have a later observation at distance 0, so they keep no terminal weight).
function WPF11_weights(p, k)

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



# Profit of every λ, smoothing share and equal weights at each decision.
profit(w, y) = (x = best_price(prices[1:length(w)], w, c); x <= y + 1e-9 ? x - c : 0.0)
WPF = zeros(H, 32); smoothing = zeros(H, length(shares)); clairvoyant = zeros(H)
for d in 1:H

        T = first_week + d - 2; y = prices[T + 1]; clairvoyant[d] = max(y - c, 0.0)
        for k in 1:32; WPF[d, k] = profit(WPF11_weights(prices[1:T], k), y); end
        for (k, α) in enumerate(shares); w = α == 1 ? [t == T ? 1.0 : 0.0 for t in 1:T] : [(1 - α)^(T - t) for t in 1:T]; smoothing[d, k] = profit(w ./ sum(w), y); end

end

# Scores of the test weeks with equal weights at 100, as in every-product-score.jl.
tuned(G) = (so_far = cumsum(G, dims = 1); [G[d, best_one(so_far[d - 1, :])] for d in test])
score(z) = 100 * sum(clairvoyant[test] .- z) / sum(clairvoyant[test] .- WPF[test, 32])
@printf("%s, %d weeks, p = %.2f, test scores smoothing %.1f and WPF11 %.1f\n", name, W, typical, score(tuned(smoothing)), score(tuned(WPF)))

# Weights on every week up to each test week, for the λ with the most profit over the decisions before
# it (the λ that WPF11 uses to price the next week).
weights = zeros(now, length(decisions))
for (j, T) in enumerate(decisions)

        k = best_one(vec(sum(WPF[1:(T + 1 - first_week), :], dims = 1)))
        weights[1:T, j] = WPF11_weights(prices[1:T], k)
        @printf("week %d (%s), λ p = %.3g, price %.2f (SAA %.2f), next price %.2f, weights %s\n", T, weeks[T], k == 1 ? 0.0 : k == 32 ? Inf : WPF11_grid[k - 1], best_price(prices[1:T], weights[1:T, j], c), best_price(prices[1:T], fill(1 / T, T), c), prices[T + 1], join([@sprintf("%s %.2f %.3f", weeks[t], prices[t], weights[t, j]) for t in 1:T if weights[t, j] > 1e-6], ", "))

end

open("data/pricing-example.tsv", "w") do f
        println(f, "week\tprice\t" * join(["weight " * string(weeks[T]) for T in decisions], "\t"))
        for t in 1:now; println(f, weeks[t], "\t", prices[t], "\t", join(round.(weights[t, :], digits = 6), "\t")); end
end
