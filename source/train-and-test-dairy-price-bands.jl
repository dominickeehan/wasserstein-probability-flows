using CSV, LinearAlgebra, Statistics, Printf
using JuMP, Gurobi

include("weights.jl")
include("interior-point-WPF-weights.jl")

# Trains and tests SAA, windowing, smoothing, WPF11 and WPF22 out of sample on price bands for the
# five dairy products in data/dairy-prices-twice-monthly.csv. Saves the results to
# data/train-and-test-dairy-price-bands.csv.
# Run as julia -t 4 source/train-and-test-dairy-price-bands.jl.
#
# After the first auction of month o the band [l_h, u_h] of a product covers its log price change
# x_{o+h} - x_o in every month h = 1, ..., L up to the end of the following season (seasons run from
# June to May), so L is between 13 and 24. Scenario s = 1, ..., o - L is the path of changes ξ_s
# that followed month s, with weight w_s, and the band solves
#       min_{l, u}  (1/L) Σ_h (u_h - l_h) + (2/α) Σ_s w_s max(0, max_h (ξ_sh - u_h), max_h (l_h - ξ_sh)),
# its mean width plus 2/α times the expected largest distance of the path outside it. At the optimum
# the weighted probability that a path leaves the band in some month is α, so the band holds the
# whole path with probability 1 - α. The loss of a band is this objective for the realized path.
#
# SAA weights the paths equally, and windowing and smoothing by when they started. WPF11 (W1 penalty
# with L1 distances) and WPF22 (squared W2 penalty with L2 distances) weight the pairs of
# consecutive log price vectors (x_t, x_{t+1}) as in the paper. A path gets its last pair's weight.



# Band holds the whole path with probability 1 - α.
α = 0.2

# Parameters are tuned on the bands of the forecasts made in the last three years.
tuning_window = 36



# Log prices ($1000/t) at the first auction of each month from June 2010.
products = [:AMF, :BUT, :BMP, :SMP, :WMP]
rows = [row for row in CSV.File("data/dairy-prices-twice-monthly.csv") if row.Auction == 1]
X = [log.(Float64.([getproperty(row, product) for product in products])/1000) for row in rows]
dates = [String(row.Date) for row in rows]
T, J = length(X), length(products)

# Season of each month, named by the year it starts in June, and the last month of each season.
month_number(date) = findfirst(==(date[1:3]), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
season = [2000 + parse(Int, date[end-1:end]) - (month_number(date) < 6 ? 1 : 0) for date in dates]
season_end = Dict(s => findlast(==(s), season) for s in unique(season))

# Months in the band of the forecast made after month o, up to the end of the season after that of
# month o + 1.
band_length(o) = season_end[season[o+1]] - o + 12

# Test forecasts from May 2017 to the last one whose band has ended, after the forecasts that tune
# the first of them.
test_start = findfirst(==("May-17"), dates)
tests = [o for o in test_start:T-1 if o + band_length(o) <= T]
forecasts = test_start-tuning_window:tests[end]

# Log price changes of product j over the L months after month s.
path(s, L, j) = [X[s+h][j] - X[s][j] for h in 1:L]



# Grids of parameters. The WPF penalties span effective numbers of paths from 2 to all of them at
# the first test forecast, as the windows and smoothing rates do.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
windowing_grid = Float64.(unique(ceil.(Int, LogRange(2, T, 40))))
smoothing_grid = [0; LogRange(1e-4, 2/3, 40)]
WPF11_grid = [LogRange(10^0.3, 10^2.5, 40); Inf]
WPF22_grid = [LogRange(10^1.2, 10^4.5, 40); Inf]
methods = [("SAA", [0.0]),
           ("Windowing", windowing_grid),
           ("Smoothing", smoothing_grid),
           ("WPF11", WPF11_grid),
           ("WPF22", WPF22_grid)]

# Pairs of consecutive log price vectors and the WPF arc costs between them.
price_pairs = [[X[t]; X[t+1]] for t in 1:T-1]
WPF11_costs = [norm(ξ - ζ, 1) for ξ in price_pairs, ζ in price_pairs]
WPF22_costs = [i == k ? 0.0 : norm(price_pairs[i] - price_pairs[k], 2)^2/abs(k - i) for i in eachindex(price_pairs), k in eachindex(price_pairs)]

# Weights on the o - L paths after month o. A path from month s gets the WPF weight of its last pair
# s + L - 1 among the pairs 1, ..., o - 1.
function path_weights(method, parameter, o)

        L = band_length(o)
        n = o - L
        if method == "SAA"; return fill(1/n, n); end
        if method == "Windowing"; return windowing_weights(1:n, round(Int, parameter), nothing); end
        if method == "Smoothing"; return smoothing_weights(1:n, parameter, nothing); end
        C = method == "WPF11" ? WPF11_costs : WPF22_costs
        e = parameter == Inf ? fill(1/(o - 1), o - 1) : interior_point_WPF(view(C, 1:o-1, 1:o-1), parameter)[2]
        w = e[L:o-1]

        return w/sum(w)
end

# Weights of every method, parameter and forecast.
weights = Dict(method => Matrix{Vector{Float64}}(undef, T, length(grid)) for (method, grid) in methods)
for (method, grid) in methods
        Threads.@threads :greedy for (o, k) in collect(Iterators.product(reverse(forecasts), eachindex(grid))); weights[method][o, k] = path_weights(method, grid[k], o); end
end



# Linear program of the band for the scenario paths in the rows of Ξ. Weights enter only through the
# objective coefficients of v, so one model serves every method and parameter.
environment = Gurobi.Env()
function band_model(Ξ)

        n, L = size(Ξ)
        model = direct_model(Gurobi.Optimizer(environment))
        set_silent(model)
        set_attribute(model, "Threads", 1)
        set_attribute(model, "Method", 0)
        @variable(model, u[1:L])
        @variable(model, l[1:L])
        @variable(model, v[1:n] >= 0)
        @constraint(model, [s in 1:n, h in 1:L], v[s] + u[h] >= Ξ[s, h])
        @constraint(model, [s in 1:n, h in 1:L], v[s] - l[h] >= -Ξ[s, h])
        @objective(model, Min, sum(u - l)/L + sum(v)/n)

        return model, u, l, v
end

# Band for the weights w, solved by the primal simplex method from the last basis.
function band!(model, u, l, v, w)

        for s in eachindex(w); set_objective_coefficient(model, v[s], (2/α)*w[s]); end
        optimize!(model)

        return value.(l), value.(u)
end

# Loss of the band [l, u] for the realized path d.
band_loss(l, u, d) = mean(u - l) + (2/α)*max(0.0, maximum(d - u), maximum(l - d))

# Loss of the band of every forecast, parameter and product, whether the realized path stayed inside
# it and its mean width.
losses = Dict(method => fill(NaN, T, length(grid), J) for (method, grid) in methods)
inside = Dict(method => falses(T, length(grid), J) for (method, grid) in methods)
widths = Dict(method => fill(NaN, T, length(grid), J) for (method, grid) in methods)
for o in forecasts, j in 1:J

        L = band_length(o)
        Ξ = stack([path(s, L, j) for s in 1:o-L])'
        d = path(o, L, j)
        model, u, l, v = band_model(Ξ)
        for (method, grid) in methods, k in eachindex(grid)
                lower, upper = band!(model, u, l, v, weights[method][o, k])
                losses[method][o, k, j] = band_loss(lower, upper, d)
                inside[method][o, k, j] = all(lower .- 1e-9 .<= d .<= upper .+ 1e-9)
                widths[method][o, k, j] = mean(upper - lower)
        end
end



# Parameter for the forecast after month o with the lowest total loss over the products in the
# forecasts of the last tuning_window months whose bands had ended. Ties go to the most uniform
# weights, which come first for smoothing and last for windowing and WPF.
function tuned_parameter(method, o)

        past = [t for t in forecasts if o - tuning_window <= t < o && t + band_length(t) <= o]
        totals = vec(sum(losses[method][past, :, :], dims = (1, 3)))
        tied = findall(<=(minimum(totals) + 1e-9*abs(minimum(totals))), totals)

        return method == "Smoothing" ? first(tied) : last(tied)
end

# Loss of the tuned band of each test forecast (rows) and product (columns).
tuned_losses(method) = stack([losses[method][o, tuned_parameter(method, o), :] for o in tests])'

# t statistic over the test seasons of the difference in mean loss between two methods.
test_seasons = unique(season[o+1] for o in tests)
season_means(method) = [mean(tuned_losses(method)[[i for (i, o) in enumerate(tests) if season[o+1] == s], :]) for s in test_seasons]
function t_statistic(method, comparator)

        differences = season_means(method) - season_means(comparator)

        return mean(differences)/(std(differences)/sqrt(length(differences)))
end

# Save one row of results per method, with mean losses scored against SAA = 100.
results = []
SAA_loss = mean(tuned_losses("SAA"))
@printf("%d test forecasts from %s to %s in %d seasons, %.0f%% bands\n", length(tests), dates[tests[1]], dates[tests[end]], length(test_seasons), 100*(1 - α))
for (method, _) in methods

        tuned = [tuned_parameter(method, o) for o in tests]
        push!(results, (method = method,
                        mean_loss = mean(tuned_losses(method)),
                        score = 100*mean(tuned_losses(method))/SAA_loss,
                        paths_inside = mean(inside[method][o, k, j] for (o, k) in zip(tests, tuned), j in 1:J),
                        mean_width = mean(widths[method][o, k, j] for (o, k) in zip(tests, tuned), j in 1:J),
                        t_statistic_against_SAA = method == "SAA" ? NaN : t_statistic(method, "SAA"),
                        t_statistic_against_smoothing = method == "Smoothing" ? NaN : t_statistic(method, "Smoothing"),
                        seasons_better_than_SAA = count(season_means(method) .< season_means("SAA")),
                        test_seasons = length(test_seasons),
                        first_test_forecast = dates[tests[1]],
                        last_test_forecast = dates[tests[end]]))
        @printf("%-9s score %6.1f, paths inside %5.1f%%, mean width %.3f, t %+5.2f against SAA and %+5.2f against smoothing\n",
                method, results[end].score, 100*results[end].paths_inside, results[end].mean_width, results[end].t_statistic_against_SAA, results[end].t_statistic_against_smoothing)
end
CSV.write("data/train-and-test-dairy-price-bands.csv", results)
