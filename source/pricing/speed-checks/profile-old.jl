using Serialization, Statistics, LinearAlgebra
include("../refine-functions.jl")
include("../dro-pricing.jl")
include("../ipopt-WPF.jl")

# Every method of the pricing comparison on a block of products of one supermarket, for the CX3 jobs of
# every-product.pbs and the scores of every-product-score.jl. Each product tunes every method inside
# the job and only the tuned profits and chosen parameters are saved, in out/every-product. Same weeks,
# costs, grids and tuning as constant-more.jl, refine-run.jl, constant-all-25.jl and dlba-tuned.jl.
# ARGS are the supermarket, the products and optionally rows. Without rows the products are positions
# in the random product list and with rows they are lines of the price file.
BLAS.set_num_threads(1)
const timers = Dict{String,Float64}()
tick!(k, t0) = (timers[k] = get(timers, k, 0.0) + time() - t0)
chain, positions = ARGS[1], eval(Meta.parse(ARGS[2]))
kind = length(ARGS) >= 3 ? ARGS[3] : "list"
name = "$chain-$kind-$(first(positions))-$(last(positions))"



# Weekly prices of every product over the last W weeks, with W the shortest series at this supermarket.
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = minimum(length, list)
X = reduce(hcat, [p[(end - W + 1):end] for p in list])

# The first 25% of the weeks are only collected, the next 25% tune and the last 50% are the test.
# Decision d sets the price of week first_week + d - 1 from every earlier week.
first_week = ceil(Int, 0.25W) + 1
H = W - first_week + 1
test = (ceil(Int, 0.5W) + 2 - first_week):H

# Products of this job and their unit costs, 0.3, 0.5 or 0.7 times the median price p of the first 25% of the weeks.
chosen = kind == "rows" ? collect(positions) : deserialize("temp/bidding/out/hundred-$chain.jls").thirty[positions]
products = [split(lines[i], '\t')[1] for i in chosen]
prices = X[:, chosen]
typical = vec(median(prices[1:(first_week - 1), :], dims = 1))
N = length(chosen)
costs = [0.3, 0.5, 0.7]

# Window sizes and smoothing shares from last week's price (window 1, share 1) to equal weights.
windows = unique(ceil.(Int, logrange(1, W, 30)))
shares = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]

# Bandwidths of similar weeks over p, from the closest weeks only (0) to equal weights (∞).
bands = [0.0; collect(logrange(1e-3, 1, 30)); Inf]

# WPF11 penalties λ p and WPF22 penalties λ p^2. Both methods also have λ = 0 (last week's price)
# first and λ = ∞ (equal weights) last.
WPF11_grid = collect(logrange(1, 1e3, 30))
WPF22_grid = collect(logrange(1, 1e5, 30))

# DLBA ratios ρ╱ε from last week's price (1) to equal weights (0) and radii ε over p.
ratios = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]
radii = [0.0; collect(logrange(1e-3, 1, 30))]

# DLBA weights of every ratio for each decision. They depend only on the number of past weeks.
W1_weights = [[W1_DLBA_weights(first_week + d - 2, ρ╱ε) for ρ╱ε in ratios] for d in 1:H]
W2_weights = [[W2_DLBA_weights(first_week + d - 2, ρ╱ε) for ρ╱ε in ratios] for d in 1:H]


# Methods with one parameter and their number of values.
methods = ["window", "smoothing", "similar", "WPF11", "WPF22"]
sizes = [length(windows), length(shares), length(bands), 32, 32]

# Index of the parameter with the most profit so far. Ties take the middle one.
middle(g) = g[div(end + 1, 2)]
best_one(profit_so_far) = middle(findall(>=(maximum(profit_so_far) - 1e-5), profit_so_far))

# Ratio and radius of DLBA with the most profit so far. Ties take the middle radius and then the
# middle ratio at that radius.
function best_two(profit_so_far)

        tied = findall(>=(maximum(profit_so_far) - 1e-5), profit_so_far)
        k = middle(sort(unique(g[2] for g in tied)))

        return middle(sort([g[1] for g in tied if g[2] == k])), k
end

# WPF weights of observations with counts n for distances D and penalty λ, with how they were found.
# counted_WPF gets the same arguments and retries as in varying_WPF and run_weights. If every retry
# fails Ipopt solves the same problem (:Ipopt), and if Ipopt fails too there are no weights (:neither).
function WPF_weights(D, λ, n)

        m = maximum(n)
        for ρ in (1e-10, 1e-7), tolerance in (1e-10, 1e-8, 1e-6)
                try; e = counted_WPF(D, λ / m, n ./ m; tolerance = tolerance, ρ = ρ)[2]; return max.(e, 0.0) ./ sum(max.(e, 0.0)), :interior_point; catch; end
        end
        e = Ipopt_counted_WPF(D, λ / m, n ./ m)

        return e, e === nothing ? :neither : :Ipopt
end



# Clairvoyant profit max(next price - c, 0), last week's price, equal weights and the tuned profit and
# chosen parameters of every method, for every product, test week and cost.
clairvoyant = zeros(N, length(test), 3)
previous, equal = zeros(Float32, N, length(test), 3), zeros(Float32, N, length(test), 3)
tuned = Dict(m => zeros(Float32, N, length(test), 3) for m in [methods; "DLBA W1"; "DLBA W2"])
choice = Dict(m => zeros(UInt8, N, length(test), 3) for m in methods)
DLBA_choice = Dict(m => zeros(UInt8, N, length(test), 3, 2) for m in ["DLBA W1", "DLBA W2"])

# WPF solves of each product that needed Ipopt or the neighbouring λ.
fallbacks = [NamedTuple[] for i in 1:N]
started = time()
Threads.@threads :greedy for i in 1:N

        # Profit of every parameter of every method in every week, rounded to Float32 as in the earlier
        # saved runs. G holds the methods with one parameter and P1 and P2 the two DLBAs.
        G = [zeros(Float32, H, n, 3) for n in sizes]
        P1, P2 = zeros(Float32, H, length(ratios), length(radii), 3), zeros(Float32, H, length(ratios), length(radii), 3)
        for d in 1:H

                T = first_week + d - 2
                p = prices[1:T, i]
                y = prices[T + 1, i]
                if d in test; for s in 1:3; clairvoyant[i, d - first(test) + 1, s] = max(y - costs[s] * typical[i], 0.0); end; end

                # Profit of the best price for weights w, for parameter k of method m.
                function record(m, k, w); for s in 1:3; c = costs[s] * typical[i]; x = best_price(p, w, c); G[m][d, k, s] = x <= y + 1e-9 ? x - c : 0.0; end; end
                last_week = [t == T ? 1.0 : 0.0 for t in 1:T]

                t0 = time()
                for (k, n) in enumerate(windows); w = [t > T - n ? 1.0 : 0.0 for t in 1:T]; record(1, k, w ./ sum(w)); end
                for (k, α) in enumerate(shares); w = α == 1 ? last_week : [(1 - α)^(T - t) for t in 1:T]; record(2, k, w ./ sum(w)); end
                for (k, h) in enumerate(bands); record(3, k, h == Inf ? fill(1 / T, T) : similar_weights(p, h * typical[i])); end

                tick!("simple", t0); t0 = time()
                # WPF11 on the runs of equal prices and WPF22 on every week, with the same two ends. A solve
                # that neither counted_WPF nor Ipopt can do takes the weights of the next smaller λ, which
                # starts from last week's price at λ = 0. Every solve that needs Ipopt or a neighbour is listed.
                for m in (4, 5); record(m, 1, last_week ./ sum(last_week)); record(m, 32, ones(T) ./ T); end
                v, n, starts = price_runs(p)
                distances = [abs(v[a] - v[b]) for a in eachindex(v), b in eachindex(v)]
                neighbour = last_week ./ sum(last_week)
                for k in 1:30

                        e, how = length(v) == 1 ? ([1.0], :interior_point) : WPF_weights(distances .* (WPF11_grid[k] / typical[i]), 1.0, n)
                        if how != :interior_point; push!(fallbacks[i], (product = chosen[i], decision = d, method = "WPF11", λ_index = k + 1, how)); end
                        if how == :neither; w = neighbour; else; w = zeros(T); w[starts] .= e; w = w ./ sum(w); end
                        record(4, k + 1, w)
                        neighbour = w

                end
                tick!("WPF11", t0); t0 = time()
                C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical[i]^2 for t in 1:T, u in 1:T]
                same = all(==(p[1]), p)
                neighbour = last_week ./ sum(last_week)
                for k in 1:30

                        w, how = same ? (fill(1 / T, T), :interior_point) : WPF_weights(C, WPF22_grid[k], ones(T))
                        if how != :interior_point; push!(fallbacks[i], (product = chosen[i], decision = d, method = "WPF22", λ_index = k + 1, how)); end
                        if how == :neither; w = neighbour; end
                        record(5, k + 1, w)
                        neighbour = w

                end

                tick!("WPF22", t0); t0 = time()
                v = sort(unique(p))
                at = [searchsortedfirst(v, z) for z in p]
                for j in eachindex(ratios)

                        q1, q2 = zeros(length(v)), zeros(length(v))
                        for t in 1:T; q1[at[t]] += W1_weights[d][j][t]; q2[at[t]] += W2_weights[d][j][t]; end
                        for (k, ε) in enumerate(radii), s in 1:3

                                c = costs[s] * typical[i]
                                x = W1_DRO_price(v, q1, ε * typical[i], c)[1]; P1[d, j, k, s] = x <= y + 1e-9 ? x - c : 0.0
                                x = W2_DRO_price(v, q2, ε * typical[i], c)[1]; P2[d, j, k, s] = x <= y + 1e-9 ? x - c : 0.0

                        end
                end
                tick!("DLBA", t0)
        end

        # Last week's price is window 1 and equal weights are the longest window, which covers every past week.
        previous[i, :, :] .= G[1][test, 1, :]
        equal[i, :, :] .= G[1][test, end, :]

        # Each test week uses the parameters with the most profit since tuning started.
        for (m, method) in enumerate(methods), s in 1:3

                profit_so_far = cumsum(Float64.(G[m][:, :, s]), dims = 1)
                for (j, d) in enumerate(test); k = best_one(view(profit_so_far, d - 1, :)); tuned[method][i, j, s] = G[m][d, k, s]; choice[method][i, j, s] = k; end

        end
        for (method, P) in (("DLBA W1", P1), ("DLBA W2", P2)), s in 1:3

                profit_so_far = cumsum(Float64.(P[:, :, :, s]), dims = 1)
                for (j, d) in enumerate(test); a, k = best_two(view(profit_so_far, d - 1, :, :)); tuned[method][i, j, s] = P[d, a, k, s]; DLBA_choice[method][i, j, s, :] .= (a, k); end

        end
end
seconds = round(Int, time() - started)
fallbacks = reduce(vcat, fallbacks)
println(name, ", ", N, " products, ", H, " decisions, ", seconds, " s, WPF solves by Ipopt ", count(f -> f.how == :Ipopt, fallbacks), ", by the neighbouring λ ", count(f -> f.how == :neither, fallbacks)); flush(stdout)

println(timers)
serialize("temp/bidding/speed-checks/$name-old.jls", (; chain, kind, chosen, products, W, first_week, test, costs, typical, clairvoyant, previous, equal, tuned, choice, DLBA_choice, fallbacks, seconds))
