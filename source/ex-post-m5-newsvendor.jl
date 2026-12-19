using Serialization, LinearAlgebra, Statistics, Printf

include("interior-point-WPF-weights.jl")

# Ex post multivariate newsvendor screen on the M5 sales from prepare-m5.jl and
# prepare-m5-wisconsin.jl, saving every parameter's losses to temp/m5/out for
# tabulate-m5-newsvendor.jl. Each series is a vector of demands ordered together.
#       store-department   the 7 department totals of a store (10 series)
#       department-stores  one department's totals in the 10 stores (7 series)
#       top-items          a store's 5 best-selling items (10 series)
#       store-foods        the 3 FOODS department totals of a store (10 series)
#       state-foods        the FOODS department totals of a state's stores (3 series, 9-12 dims)
#       chain-foods        the FOODS department totals of all 10 stores (1 series, 30 dims)
#       wi-snap-items-K    the K most SNAP-sensitive FOODS items of each Wisconsin store and of the
#                          state totals (4 series, K dims)
# Each target period is ordered from a pool of the N latest periods available lead periods before it.
#       weekday   the N latest same weekdays, so lead is in weeks (1 = the same weekday a week ago)
#       all       the N latest days
#       weekly    weekly totals (Saturday to Friday), the N latest weeks
# The pool is weighted by SAA, windowing, smoothing, WPF11 (L1 distances) and WPF22 (squared W2
# penalty, L2 distances), 30 parameters each, and each dimension orders the weighted quantile at
# the critical ratios 0.5, 0.8 (underage cost 4, overage 1) and 0.9. Distances are between demand
# vectors in units (raw), log(1 + units) (log) or log(1 + units) less its median over the 13
# periods before it at the pool's spacing, or as many as there are (relative), a period's demand
# against the recent level. With the last argument volatility, WPF11 and WPF22 are also run with a
# time-varying penalty λ[t] ∝ 1 / volatility (WPF11) or 1 / volatility^2 (WPF22), where the
# volatility of a step is the mean distance between consecutive pool periods over the 8 steps up
# to it. ENV SERIES (names separated by commas) keeps only those series.
# The pinball loss of every parameter at every target is saved, and the summary gives the best fixed
# parameter in hindsight (ex post) with SAA = 100. Run as
# julia -t 6 source/ex-post-m5-newsvendor.jl grouping pool N lead distance step [volatility].



# Setting of this run.
const grouping, pool_kind = ARGS[1], ARGS[2]
const N, lead = parse(Int, ARGS[3]), parse(Int, ARGS[4])
const distance_kind = ARGS[5]
const step = parse(Int, ARGS[6])
const with_volatility = length(ARGS) > 6 && ARGS[7] == "volatility"
const grid_size = 30
const τs = [0.5, 0.8, 0.9]

const A = deserialize("temp/m5-data/m5-aggregates.jls")
const christmas = findall(==("Christmas"), A.calendar.event)

# K FOODS items with the largest SNAP lift in the first two years (prepare-m5-wisconsin.jl) among
# those selling at least one unit a day then, in each Wisconsin store and in the state totals.
function wisconsin_items(K)

        W = deserialize("temp/m5-data/m5-wisconsin-foods.jls")
        pick(o) = (keep = findall(>=(1.0), o.mean_units); o.sales[:, keep[sortperm(o.lift[keep], rev = true)[1:K]]])

        return [[(s, pick(W.stores[s])) for s in ["WI_1", "WI_2", "WI_3"]]; [("WI", pick(W.state))]]
end

# Daily series of each grouping as (name, days × dimensions), as weekly totals for the weekly pool.
daily_series = grouping == "store-department" ? [(s, A.store_department[:, k, :]) for (k, s) in enumerate(A.stores)] :
               grouping == "department-stores" ? [(d, A.store_department[:, :, k]) for (k, d) in enumerate(A.departments)] :
               grouping == "store-foods" ? [(s, A.store_department[:, k, 1:3]) for (k, s) in enumerate(A.stores)] :
               grouping == "state-foods" ? [(state, reshape(A.store_department[:, startswith.(A.stores, state), 1:3], size(A.store_department, 1), :)) for state in ["CA", "TX", "WI"]] :
               grouping == "chain-foods" ? [("chain", reshape(A.store_department[:, :, 1:3], size(A.store_department, 1), :))] :
               startswith(grouping, "wi-snap-items-") ? wisconsin_items(parse(Int, split(grouping, "-")[end])) :
               [(s, A.items[s].sales[:, 1:5]) for s in A.stores]
weekly(X) = reduce(vcat, [sum(X[7(w - 1) + 1:7w, :], dims = 1) for w in 1:size(X, 1) ÷ 7])
all_series = pool_kind == "weekly" ? [(name, weekly(X)) for (name, X) in daily_series] : daily_series
const series = haskey(ENV, "SERIES") ? filter(x -> x[1] in split(ENV["SERIES"], ","), all_series) : all_series

# Pool of target t, oldest first, and the targets. These run from day 731 (week 105) or the first
# full pool on, every step, skipping Christmas when the stores are closed.
pool_of(t) = pool_kind == "weekday" ? collect(t - 7(lead + N - 1):7:t - 7lead) : collect(t - lead - N + 1:t - lead)
const first_target = pool_kind == "weekly" ? max(105, N + lead) : max(731, 7(lead + N - 1) + 1)
targets_of(X) = [t for t in first_target:step:size(X, 1) if !(pool_kind != "weekly" && t in christmas)]

# Methods and their parameter grids, apart from the WPF penalties, which are set on each series.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
ess(w) = 1 / sum(abs2, w)
const method_names = ["SAA"; fill("windowing", grid_size); fill("smoothing", grid_size); fill("WPF11", grid_size); fill("WPF22", grid_size);
                      with_volatility ? [fill("WPF11 vol", grid_size); fill("WPF22 vol", grid_size)] : String[]]
const smoothing_rates = LogRange(1 / (3N), 0.9, grid_size)
const window_lengths = round.(Int, LogRange(1, N, grid_size))


# WPF weights of the pool with arc costs C and penalty λ. A failed solve is retried with a looser
# tolerance, and uniform weights are used if every tolerance fails.
function terminal_weights(C, λ)

        for tolerance in (1e-10, 1e-8, 1e-6, 1e-4)
                e = try interior_point_WPF(C, λ; tolerance = tolerance)[2] catch; continue end

                return e / sum(e)
        end

        return fill(1 / size(C, 1), size(C, 1))
end

# 30 penalties from effective sample size 1.5 to 0.95 N on a pool's costs.
function penalty_grid(C)

        function bisect(target)
                low, high = log(1e-12), log(1e12)
                for _ in 1:30; middle = (low + high) / 2; ess(terminal_weights(C, exp(middle))) < target ? (low = middle) : (high = middle); end

                return exp((low + high) / 2)
        end

        return LogRange(bisect(1.5), bisect(0.95 * size(C, 1)), grid_size)
end

L1_costs(V) = [norm(V[i, :] - V[j, :], 1) for i in axes(V, 1), j in axes(V, 1)]
W2_costs(V) = [i == j ? 0.0 : norm(V[i, :] - V[j, :], 2)^2 / abs(i - j) for i in axes(V, 1), j in axes(V, 1)]

# Relative penalty of each step, (volatility / its mean)^-γ, with the volatility measured in the
# norm p. The volatility has a floor for flat stretches, such as the first periods of relative demand.
function penalty_profile(V, p, γ)

        steps = [norm(V[k + 1, :] - V[k, :], p) for k in 1:size(V, 1) - 1]
        volatility = [mean(steps[max(1, k - 7):k]) for k in eachindex(steps)]
        positive = filter(>(0), volatility)
        volatility = max.(volatility, 0.1 * mean(positive))

        return (volatility / mean(volatility)) .^ -γ
end

# Arc costs under Σ_t λ r[t] W_1(P_t, P_{t+1}) and Σ_t λ r[t] W_2(P_t, P_{t+1})^2 per unit λ.
function time_varying_costs(V)

        n = size(V, 1)
        r1, r2 = penalty_profile(V, 1, 1), penalty_profile(V, 2, 2)
        C1, C2 = zeros(n, n), zeros(n, n)
        for i in 1:n - 1
                smallest, total = Inf, 0.0
                for j in i + 1:n
                        smallest, total = min(smallest, r1[j - 1]), total + 1 / r2[j - 1]
                        C1[i, j] = C1[j, i] = norm(V[i, :] - V[j, :], 1) * smallest
                        C2[i, j] = C2[j, i] = norm(V[i, :] - V[j, :], 2)^2 / total
                end

        end

        return C1, C2
end


# Smallest value whose cumulative weight reaches τ (the newsvendor order of the weighted sample).
function weighted_quantile(values, order, w, τ)

        total = 0.0
        for i in order; total += w[i]; if total >= τ - 1e-12; return values[i]; end; end

        return values[order[end]]
end

# Pinball losses (targets × parameters × critical ratios) of a series X (periods × dimensions)
# summed over the dimensions. The WPF penalty grids are set on the pool of the first target.
function series_losses(X, targets)

        L = log.(1 .+ X)
        gap = pool_kind == "weekday" ? 7 : 1
        V = distance_kind == "raw" ? X : distance_kind == "log" ? L :
            [t <= gap ? 0.0 : L[t, d] - median(L[t - gap * min(13, (t - 1) ÷ gap):gap:t - gap, d]) for t in axes(X, 1), d in axes(X, 2)]
        C = pool_of(targets[1])
        WPF11_penalties, WPF22_penalties = penalty_grid(L1_costs(V[C, :])), penalty_grid(W2_costs(V[C, :]))
        if with_volatility; V1, V2 = time_varying_costs(V[C, :]); volatility_penalties = (penalty_grid(V1), penalty_grid(V2)); end
        losses = zeros(length(targets), length(method_names), length(τs))
        Threads.@threads :greedy for k in eachindex(targets)
                t = targets[k]
                pool = pool_of(t)
                n = length(pool)
                C11, C22 = L1_costs(V[pool, :]), W2_costs(V[pool, :])
                weights = [[fill(1 / n, n)];
                           [(w = Float64.((n:-1:1) .<= window); w / sum(w)) for window in window_lengths];
                           [(w = (1 - rate) .^ (n - 1:-1:0); w / sum(w)) for rate in smoothing_rates];
                           [terminal_weights(C11, λ) for λ in WPF11_penalties];
                           [terminal_weights(C22, λ) for λ in WPF22_penalties]]
                if with_volatility
                        C1v, C2v = time_varying_costs(V[pool, :])
                        append!(weights, [terminal_weights(C1v, λ) for λ in volatility_penalties[1]])
                        append!(weights, [terminal_weights(C2v, λ) for λ in volatility_penalties[2]])
                end
                for d in axes(X, 2)
                        values = X[pool, d]
                        order = sortperm(values)
                        for (j, w) in enumerate(weights), (s, τ) in enumerate(τs)
                                q = weighted_quantile(values, order, w, τ)
                                losses[k, j, s] += τ * max(X[t, d] - q, 0) + (1 - τ) * max(q - X[t, d], 0)
                        end

                end

        end

        return losses, WPF11_penalties, WPF22_penalties
end



# Losses of every series, saved after each one.
mkpath("temp/m5/out")
label = "$grouping-$pool_kind-N$N-lead$lead-$distance_kind-step$step" * (with_volatility ? "-volatility" : "")
results = []
time = @elapsed for (name, X) in series
        targets = targets_of(X)
        losses, WPF11_penalties, WPF22_penalties = series_losses(X, targets)
        push!(results, (name = name, targets = targets, losses = losses, WPF11_penalties = WPF11_penalties, WPF22_penalties = WPF22_penalties))
        serialize("temp/m5/out/$label.jls", (method_names = method_names, τs = τs, results = results))
end

# Each method's best fixed parameter in hindsight over all targets, series by series, with SAA = 100.
# Grid edges count the best parameters at the first or last of their 30 values.
println(@sprintf("%s: %d series, %d targets each, %.0f s", label, length(results), length(results[1].targets), time))
methods = unique(method_names)
for (s, τ) in enumerate(τs)
        scores = Dict(m => Float64[] for m in methods)
        edges = Dict(m => 0 for m in methods)
        for r in results
                totals = vec(sum(r.losses[:, :, s], dims = 1))
                for m in methods
                        columns = findall(==(m), method_names)
                        best = argmin(totals[columns])
                        push!(scores[m], 100 * totals[columns[best]] / totals[1])
                        if m != "SAA" && best in (1, grid_size); edges[m] += 1; end
                end

        end
        @printf("        τ = %.1f ex post, SAA = 100:", τ)
        for m in methods[2:end]; @printf("  %s %5.1f", m, mean(scores[m])); end
        @printf("  | WPF11 < smoothing in %d/%d, WPF22 < smoothing in %d/%d | grid edges %s\n",
                sum(scores["WPF11"] .< scores["smoothing"]), length(results), sum(scores["WPF22"] .< scores["smoothing"]), length(results),
                join(["$m $(edges[m])" for m in methods[2:end]], " "))
        if s == 2
                for (i, r) in enumerate(results)
                        @printf("                %-12s", r.name); for m in methods[2:end]; @printf(" %s %5.1f", m, scores[m][i]); end; println()
                end

        end

end
