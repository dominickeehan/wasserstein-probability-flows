using Serialization, Statistics, LinearAlgebra
include("refine-functions.jl")
include("dro-pricing.jl")
include("ipopt-WPF.jl")
include("sparse-WPF.jl")

# every-product.jl made faster for the laptop, with the same problems, grids and tuning. Results go to
# out/every-product-fast. Three changes:
#  1. WPF22 is solved by column_WPF of sparse-WPF.jl on the pairs of weeks that can carry flow. It starts
#     from the pairs that carried flow at the same λ last week and at the previous λ this week. If it
#     fails, WPF_weights solves the full problem as before.
#  2. DLBA W2 uses W2_DRO_price_fast, the same price to the last bit without boxed closures.
#  3. The settings are constants, so the loop over products compiles to typed code.
# ARGS are the supermarket, the products and optionally rows, as in every-product.jl, or draw for positions
# in the random draws of draw-300.jl. A fourth argument noWPF22 leaves WPF22 out (its tuned profits are NaN).
# A fifth argument, a number of weeks, keeps only that many of the last weeks (0 for all). A sixth argument
# grids also saves the profit of every parameter of windowing, smoothing, similar weeks and WPF11. A
# seventh argument low adds ten WPF11 penalties λ p from 0.01 to 0.63 below the usual grid. An eighth
# argument noDLBA leaves DLBA W1 and DLBA W2 out (their tuned profits are NaN), for prices with many
# distinct values where they are slow.
BLAS.set_num_threads(1)
chain, positions = ARGS[1], eval(Meta.parse(ARGS[2]))
kind = length(ARGS) >= 3 ? ARGS[3] : "list"
const skip_WPF22 = get(ARGS, 4, "") == "noWPF22"
const weeks = parse(Int, get(ARGS, 5, "0"))
const save_grids = get(ARGS, 6, "") == "grids"
const low = get(ARGS, 7, "") == "low"
const skip_DLBA = get(ARGS, 8, "") == "noDLBA"
name = "$chain-$kind-$(first(positions))-$(last(positions))" * (skip_WPF22 ? "-noWPF22" : "") * (weeks > 0 ? "-W$weeks" : "") * (save_grids ? "-grids" : "") * (low ? "-low" : "")



# Weekly prices of every product over the last W weeks, with W the shortest series at this supermarket.
lines = readlines("data/pricing-prices/$chain.tsv")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
W = weeks > 0 ? min(weeks, minimum(length, list)) : minimum(length, list)
X = reduce(hcat, [p[(end - W + 1):end] for p in list])

# The first 25% of the weeks are only collected, the next 25% tune and the last 50% are the test.
# Decision d sets the price of week first_week + d - 1 from every earlier week.
const first_week = ceil(Int, 0.25W) + 1
const H = W - first_week + 1
const test = (ceil(Int, 0.5W) + 2 - first_week):H

# Products of this job and their unit costs, 0.3, 0.5 or 0.7 times the median price p of the first 25% of the weeks.
const chosen = kind == "rows" ? collect(positions) : kind == "draw" ? deserialize("temp/bidding/out/draw-300.jls")[chain][positions] :
                                                     deserialize("temp/bidding/out/hundred-$chain.jls").thirty[positions]
products = [split(lines[i], '\t')[1] for i in chosen]
const prices = X[:, chosen]
const typical = vec(median(prices[1:(first_week - 1), :], dims = 1))
const N = length(chosen)
const costs = [0.3, 0.5, 0.7]

# Window sizes and smoothing shares from last week's price (window 1, share 1) to equal weights.
const windows = unique(ceil.(Int, logrange(1, W, 30)))
const shares = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]

# Bandwidths of similar weeks over p, from the closest weeks only (0) to equal weights (∞).
const bands = [0.0; collect(logrange(1e-3, 1, 30)); Inf]

# WPF11 penalties λ p and WPF22 penalties λ p^2. Both methods also have λ = 0 (last week's price)
# first and λ = ∞ (equal weights) last.
const WPF11_grid = low ? [collect(logrange(1e-2, 1, 11))[1:10]; collect(logrange(1, 1e3, 30))] : collect(logrange(1, 1e3, 30))
const WPF22_grid = collect(logrange(1, 1e5, 30))

# DLBA ratios ρ╱ε from last week's price (1) to equal weights (0) and radii ε over p.
const ratios = [reverse(collect(logrange(1e-3, 1, 30))); 0.0]
const radii = [0.0; collect(logrange(1e-3, 1, 30))]

# DLBA weights of every ratio for each decision. They depend only on the number of past weeks.
const W1_weights = [[W1_DLBA_weights(first_week + d - 2, ρ╱ε) for ρ╱ε in ratios] for d in 1:H]
const W2_weights = [[W2_DLBA_weights(first_week + d - 2, ρ╱ε) for ρ╱ε in ratios] for d in 1:H]


# Methods with one parameter and their number of values.
const methods = ["window", "smoothing", "similar", "WPF11", "WPF22"]
const sizes = [length(windows), length(shares), length(bands), length(WPF11_grid) + 2, 32]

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

# WPF22 weights for penalty λ by column_WPF from the pairs start, with the pairs that carry flow (:sparse).
# If column_WPF fails, WPF_weights solves the full problem as in every-product.jl and no pairs are kept.
function WPF22_weights(C, λ, start)

        try
                e, I, J, G = column_WPF(C, λ, ones(size(C, 1)), start)
                return max.(e, 0.0) ./ sum(max.(e, 0.0)), :sparse, [(I[k], J[k]) for k in eachindex(I) if G[k] > 1e-9]
        catch
        end
        w, how = WPF_weights(C, λ, ones(size(C, 1)))

        return w, how, Tuple{Int, Int}[]
end



# Clairvoyant profit max(next price - c, 0), last week's price, equal weights and the tuned profit and
# chosen parameters of every method, for every product, test week and cost.
const clairvoyant = zeros(N, length(test), 3)
const previous, equal = zeros(Float32, N, length(test), 3), zeros(Float32, N, length(test), 3)
const tuned = Dict(m => zeros(Float32, N, length(test), 3) for m in [methods; "DLBA W1"; "DLBA W2"])
const choice = Dict(m => zeros(UInt8, N, length(test), 3) for m in methods)
const DLBA_choice = Dict(m => zeros(UInt8, N, length(test), 3, 2) for m in ["DLBA W1", "DLBA W2"])

# WPF solves of each product that needed Ipopt or the neighbouring λ, and WPF22 solves that column_WPF
# could not do and WPF_weights did on the full problem.
const fallback_lists = [NamedTuple[] for i in 1:N]
const grids = save_grids ? [zeros(Float32, N, H, n, 3) for n in sizes[1:4]] : nothing
const full_solves = zeros(Int, N)
started = time()
Threads.@threads :greedy for i in 1:N

        # Profit of every parameter of every method in every week, rounded to Float32 as in the earlier
        # saved runs. G holds the methods with one parameter and P1 and P2 the two DLBAs.
        G = [zeros(Float32, H, n, 3) for n in sizes]
        P1, P2 = zeros(Float32, H, length(ratios), length(radii), 3), zeros(Float32, H, length(ratios), length(radii), 3)

        # Pairs of weeks with WPF22 flow at each λ in the last decision.
        last_pairs = [Tuple{Int, Int}[] for k in 1:30]
        for d in 1:H

                T = first_week + d - 2
                p = prices[1:T, i]
                y = prices[T + 1, i]
                if d in test; for s in 1:3; clairvoyant[i, d - first(test) + 1, s] = max(y - costs[s] * typical[i], 0.0); end; end

                # Profit of the best price for weights w, for parameter k of method m.
                function record(m, k, w); for s in 1:3; c = costs[s] * typical[i]; x = best_price(p, w, c); G[m][d, k, s] = x <= y + 1e-9 ? x - c : 0.0; end; end
                last_week = [t == T ? 1.0 : 0.0 for t in 1:T]

                # Windowing, smoothing and similar weeks.
                for (k, n) in enumerate(windows); w = [t > T - n ? 1.0 : 0.0 for t in 1:T]; record(1, k, w ./ sum(w)); end
                for (k, α) in enumerate(shares); w = α == 1 ? last_week : [(1 - α)^(T - t) for t in 1:T]; record(2, k, w ./ sum(w)); end
                for (k, h) in enumerate(bands); record(3, k, h == Inf ? fill(1 / T, T) : similar_weights(p, h * typical[i])); end

                # WPF11 on the runs of equal prices and WPF22 on every week, with the same two ends. A solve
                # that neither counted_WPF nor Ipopt can do takes the weights of the next smaller λ, which
                # starts from last week's price at λ = 0. Every solve that needs Ipopt or a neighbour is listed.
                for m in (4, 5); record(m, 1, last_week ./ sum(last_week)); record(m, sizes[m], ones(T) ./ T); end
                v, n, starts = price_runs(p)
                distances = [abs(v[a] - v[b]) for a in eachindex(v), b in eachindex(v)]
                neighbour = last_week ./ sum(last_week)
                for k in eachindex(WPF11_grid)

                        e, how = length(v) == 1 ? ([1.0], :interior_point) : WPF_weights(distances .* (WPF11_grid[k] / typical[i]), 1.0, n)
                        if how != :interior_point; push!(fallback_lists[i], (product = chosen[i], decision = d, method = "WPF11", λ_index = k + 1, how)); end
                        if how == :neither; w = neighbour; else; w = zeros(T); w[starts] .= e; w = w ./ sum(w); end
                        record(4, k + 1, w)
                        neighbour = w

                end
                C = skip_WPF22 ? zeros(0, 0) : [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical[i]^2 for t in 1:T, u in 1:T]
                same = all(==(p[1]), p)
                neighbour = last_week ./ sum(last_week)
                start = same || skip_WPF22 ? Tuple{Int, Int}[] : start_pairs(p)
                pairs = Tuple{Int, Int}[]
                for k in (skip_WPF22 ? (1:0) : (1:30))

                        if same
                                w, how = fill(1 / T, T), :interior_point
                        else
                                w, how, pairs = WPF22_weights(C, WPF22_grid[k], [start; pairs; last_pairs[k]])
                                last_pairs[k] = pairs
                                if how != :sparse; full_solves[i] += 1; end
                        end
                        if how ∉ (:sparse, :interior_point); push!(fallback_lists[i], (product = chosen[i], decision = d, method = "WPF22", λ_index = k + 1, how)); end
                        if how == :neither; w = neighbour; end
                        record(5, k + 1, w)
                        neighbour = w

                end

                # DLBA W1 and DLBA W2 at every ratio, radius and cost.
                v = sort(unique(p))
                at = [searchsortedfirst(v, z) for z in p]
                for j in (skip_DLBA ? (1:0) : eachindex(ratios))

                        q1, q2 = zeros(length(v)), zeros(length(v))
                        for t in 1:T; q1[at[t]] += W1_weights[d][j][t]; q2[at[t]] += W2_weights[d][j][t]; end
                        for (k, ε) in enumerate(radii), s in 1:3

                                c = costs[s] * typical[i]
                                x = W1_DRO_price(v, q1, ε * typical[i], c)[1]; P1[d, j, k, s] = x <= y + 1e-9 ? x - c : 0.0
                                x = W2_DRO_price_fast(v, q2, ε * typical[i], c)[1]; P2[d, j, k, s] = x <= y + 1e-9 ? x - c : 0.0

                        end
                end
        end

        # Last week's price is window 1 and equal weights are the longest window, which covers every past week.
        previous[i, :, :] .= G[1][test, 1, :]
        if save_grids; for m in 1:4; grids[m][i, :, :, :] .= G[m]; end; end
        equal[i, :, :] .= G[1][test, end, :]

        # Each test week uses the parameters with the most profit since tuning started.
        for (m, method) in enumerate(methods), s in 1:3

                if method == "WPF22" && skip_WPF22; tuned[method][i, :, s] .= NaN32; continue; end
                profit_so_far = cumsum(Float64.(G[m][:, :, s]), dims = 1)
                for (j, d) in enumerate(test); k = best_one(view(profit_so_far, d - 1, :)); tuned[method][i, j, s] = G[m][d, k, s]; choice[method][i, j, s] = k; end

        end
        for (method, P) in (("DLBA W1", P1), ("DLBA W2", P2)), s in 1:3

                if skip_DLBA; tuned[method][i, :, s] .= NaN32; continue; end
                profit_so_far = cumsum(Float64.(P[:, :, :, s]), dims = 1)
                for (j, d) in enumerate(test); a, k = best_two(view(profit_so_far, d - 1, :, :)); tuned[method][i, j, s] = P[d, a, k, s]; DLBA_choice[method][i, j, s, :] .= (a, k); end

        end
end
seconds = round(Int, time() - started)
fallbacks = reduce(vcat, fallback_lists)
println(name, ", ", N, " products, ", H, " decisions, ", seconds, " s, WPF solves by Ipopt ", count(f -> f.how == :Ipopt, fallbacks), ", by the neighbouring λ ", count(f -> f.how == :neither, fallbacks), ", WPF22 on the full problem ", sum(full_solves)); flush(stdout)

mkpath("temp/bidding/out/every-product-fast")
serialize("temp/bidding/out/every-product-fast/$name.jls", (; chain, kind, chosen, products, W, first_week, test, costs, typical, clairvoyant, previous, equal, tuned, choice, DLBA_choice, fallbacks, full_solves, seconds, grids))
