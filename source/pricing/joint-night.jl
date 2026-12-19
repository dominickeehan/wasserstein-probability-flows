using Distributed, Serialization, Printf, Statistics, Random
addprocs(12)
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
# Overnight run of 17 December 2026 over 18 supermarkets. Two distances between weeks: plain dollars (the main one) and
# each product divided by its median price over the first 25% of the weeks. Groups are product categories (brands at
# Metro, Loblaws and No Frills) of at least 10 products, all products together and random draws. Main test, fixed before
# the run: WPF22 in dollars against smoothing and windowing on the categories of Billa, Spar, ParknShop, Jasons, Watsons and
# Aeon, about 12 values per method, tuned on every past week, last 50% of the weeks tested.
using Dates
short = ["coles", "woolworths", "metro", "loblaws", "nofrills", "hofer", "sparSi", "walmart", "voila", "saveonfoods", "tandt", "galleria"]; hong_kong = ["watsons", "aeon", "jasons", "parknshop"]; long = ["spar", "billa"]
night_runs = []
for chain in [short; hong_kong; long]
        n = countlines("data/pricing-prices/$chain.tsv"); group = readlines("data/pricing-prices/$chain-groups.txt"); stages = chain in short ? (1, 1) : chain in hong_kong ? (2, 5) : (3, 6)
        names = sort([g for g in unique(group) if g != "None" && count(==(g), group) >= 10]); names = shuffle(MersenneTwister(1), names)[1:min(end, chain in long ? 12 : 25)]
        for (v, variant) in enumerate(("dollars", "normalised"))
                push!(night_runs, (stages[v], chain, variant, "all", collect(1:n)))
                for g in names; push!(night_runs, (stages[v], chain, variant, "group $g", findall(==(g), group))); end
                for size in (10, 25, 50, 100), draw in 1:(chain in short ? 10 : 3); size < n && push!(night_runs, (chain in short ? 4 : 7, chain, variant, "random $size $draw", sort(shuffle(MersenneTwister(100size + draw), 1:n)[1:size]))); end
        end
end
ONLY = get(ENV, "ONLY", ""); finish = DateTime(get(ENV, "FINISH", "2026-12-17T09:30:00")); started = time()
for (_, chain, variant, name, members) in sort(night_runs, by = first, alg = MergeSort)
        file = "temp/bidding/out/night/$chain-$variant-$name.jls"
        (isfile(file) || now() > finish || (ONLY != "" && "$chain-$variant-$name" != ONLY)) && continue
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$chain.tsv")]
        W = minimum(length, list); X = reduce(hcat, [p[(end - W + 1):end] for p in list])[:, members]; n = length(members)
        first_week = ceil(Int, 0.25W) + 1; typical = vec(median(X[1:(first_week - 1), :], dims = 1)); windows = unique(round.(Int, exp.(range(log(2), log(0.95W), length = 24)))); Z = variant == "dollars" ? X : X ./ typical'
        D = [sum(abs(Z[i, k] - Z[j, k]) for k in 1:n) for i in 1:W, j in 1:W]; C = [i == j ? 0.0 : sum((Z[i, k] - Z[j, k])^2 for k in 1:n) / abs(j - i) for i in 1:W, j in 1:W]
        early = [(i, j) for j in 2:(first_week - 1) for i in 1:(j - 1)]; m1 = median(D[i, j] for (i, j) in early); m2 = median(C[i, j] * (j - i) for (i, j) in early)
        if m1 < 1e-9; println("skipped $chain $name, no price moved in the first 25%"); continue; end
        λ1 = [10.0^(k / 4) for k in -60:60 if 0.3 <= 10.0^(k / 4) * m1 <= 300]; λ2 = [10.0^(k / 2.5) for k in -60:60 if 0.1 <= 10.0^(k / 2.5) * m2 <= 10000]
        results = pmap(t -> week_profits(X, D, C, λ1, λ2, typical, windows, t), first_week:W)
        serialize(file, (; chain, variant, name, W, n, first_week, costs, windows, shares, λ1, λ2, m1, m2, profits = first.(results), clairvoyant = last.(results)))
        @printf("%s %s %s: %d products, %d failed solves, %.0f s\n", chain, variant, name, n, sum(fetch(@spawnat w failed_runs[]) for w in workers()), time() - started); flush(stdout)
end
println("finished at ", now(), ", ", length(readdir("temp/bidding/out/night")), " of ", length(night_runs), " runs")
