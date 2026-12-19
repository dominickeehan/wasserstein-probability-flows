using Distributed, Serialization, Printf, Statistics, Random
addprocs(8)
@everywhere include("wpf-helpers.jl")
@everywhere include("counted-WPF.jl")

# Pricing every product of a supermarket against its shelf prices as one joint problem. One observation is a week
# with the prices of all products, so there is one WPF problem, one penalty and one set of weights per week. Distance
# between two weeks is a norm of the price differences, each divided by the product's
# median price over the first 25% of the weeks. Each week every
# product gets the price of highest weighted profit, total profit is recorded and the week joins the data.
# First 25% of the weeks only collect prices. julia joint-roll.jl CHAIN...
@everywhere begin
        const costs = [0.3, 0.5, 0.7]
        const shares = [10.0^(k / 8) for k in -24:-1]
        last_weights(T, k) = [i > T - min(k, T) ? 1 / min(k, T) : 0.0 for i in 1:T]
        smoothing_weights(T, α) = (w = (1 - α) .^ ((T - 1):-1:0); w ./ sum(w))

        # Price of highest weighted profit among the scenario prices, with ties going to the lower one.
        function best_price(values, order, w, cost)

                tail, best, x, i = sum(w), 0.0, Inf, 1
                @inbounds while i <= length(order)
                        u, mass = values[order[i]], 0.0
                        while i <= length(order) && values[order[i]] <= u + 1e-9; mass += w[order[i]]; i += 1; end
                        if (u - cost) * tail > best + 1e-12; best, x = (u - cost) * tail, u; end
                        tail -= mass
                end

                return x
        end

        # Total profit of week t for every weighting (last price, equal, windows, smoothing, WPF11) and cost.
        function week_profits(X, D, C, λ1, λ2, typical, windows, t)

                T = t - 1
                lists = vcat([last_weights(T, 1), fill(1 / T, T)], [last_weights(T, k) for k in windows], [smoothing_weights(T, α) for α in shares], [run_weights(D[1:T, 1:T], λ, ones(T)) for λ in λ1], [run_weights(C[1:T, 1:T], λ, ones(T)) for λ in λ2])
                profits, clairvoyant = zeros(length(lists), 3), zeros(3)
                for i in axes(X, 2)
                        values = X[1:T, i]; order = sortperm(values)
                        for (s, γ) in enumerate(costs)
                                c = γ * typical[i]; clairvoyant[s] += max(0.0, X[t, i] - c)
                                for (k, w) in enumerate(lists); x = best_price(values, order, w, c); x <= X[t, i] + 1e-9 && (profits[k, s] += x - c); end
                        end
                end

                return profits, clairvoyant
        end
end
# Subsets of the products: all of them, every category of at least 10 products, and five random draws of 5 to 100.
# WPF11 has the L1 norm, WPF22 the squared Euclidean norm divided by the weeks between the two observations.
# Penalties are 8 (WPF11) and 5 (WPF22) values to every factor of 10, over the range from the last week only to equal weights.
subsets = []
for chain in ("coles", "woolworths")
        n = countlines("data/pricing-prices/$chain.tsv"); category = readlines("data/pricing-prices/$chain-categories.txt")
        push!(subsets, (1, chain, "all", collect(1:n)))
        for c in sort(unique(category)); members = findall(==(c), category); c != "None" && length(members) >= 10 && push!(subsets, (2, chain, "category-$c", members)); end
        for size in (5, 10, 25, 50, 100), draw in 1:5; push!(subsets, (2 + draw, chain, "random-$size-$draw", sort(shuffle(MersenneTwister(100size + draw), 1:n)[1:size]))); end
end
started = time()
for (_, chain, name, members) in sort(subsets, by = first)
        isfile("temp/bidding/out/sweep/$chain-$name.jls") && continue
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$chain.tsv")]
        W = minimum(length, list); X = reduce(hcat, [p[(end - W + 1):end] for p in list])[:, members]; n = length(members)
        first_week = ceil(Int, 0.25W) + 1; typical = vec(median(X[1:(first_week - 1), :], dims = 1)); windows = unique(round.(Int, exp.(range(log(2), log(0.95W), length = 25)))); Z = X ./ typical'
        D = [sum(abs(Z[i, k] - Z[j, k]) for k in 1:n) for i in 1:W, j in 1:W]; C = [i == j ? 0.0 : sum((Z[i, k] - Z[j, k])^2 for k in 1:n) / abs(j - i) for i in 1:W, j in 1:W]
        early = [(i, j) for j in 2:(first_week - 1) for i in 1:(j - 1)]; m1 = median(D[i, j] for (i, j) in early); m2 = median(C[i, j] * (j - i) for (i, j) in early)
        λ1 = [10.0^(k / 8) for k in -80:80 if 0.3 <= 10.0^(k / 8) * m1 <= 300]; λ2 = [10.0^(k / 5) for k in -80:80 if 0.1 <= 10.0^(k / 5) * m2 <= 10000]
        results = pmap(t -> week_profits(X, D, C, λ1, λ2, typical, windows, t), first_week:W)
        serialize("temp/bidding/out/sweep/$chain-$name.jls", (; chain, name, W, n, first_week, costs, windows, shares, λ1, λ2, m1, m2, profits = first.(results), clairvoyant = last.(results)))
        @printf("%s %s: %d products, %d failed solves, %.0f s\n", chain, name, n, sum(fetch(@spawnat w failed_runs[]) for w in workers()), time() - started); flush(stdout)
end
