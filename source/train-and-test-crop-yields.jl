using CSV, Statistics, LinearAlgebra, Printf

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("squared-WPF-weights.jl")

# Trains and tests SAA, WPF11, WPF22, smoothing and windowing out of sample on committing a crop
# before each season, for the yields of the French départements and Canadian provinces in
# data/crop-yields-*.csv (from download-crop-yields.jl). This is the problem of
# train-and-test-daily-firming-solar-fleets.jl with a year's yield in place of a day's energy. Each
# series is run on its yields and on its yields rescaled to its recent best yield at the decision.
# Saves one row for each series, rescaling, penalty and method to data/train-and-test-crop-yields.csv
# and the mean relative regret of each crop and year to data/train-and-test-crop-yields-by-year.csv
# for tabulate-crop-yields.jl.
# Run as julia -t 6 source/train-and-test-crop-yields.jl.



# Each tonne committed earns 1 and each tonne short of the commitment costs one of these penalties.
penalties = [1.11, 1.33, 2.0]

# Scenarios of a year are the last pool_years yields before it. The relative yield of a year is its
# yield over the highest of the last reference_years yields up to it.
pool_years = 40
reference_years = 7

# First tuning_years test years only tune the parameters. Series with fewer than minimum_years
# yields are left out.
tuning_years = 15
minimum_years = 90

# Grids of 15 parameters for each method. The WPF penalties are set on the pool of the last test year.
grid_size = 15
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
smoothing_rates = LogRange(1 / (3 * pool_years), 0.9, grid_size)
window_lengths = LogRange(1, pool_years, grid_size)
method_names = ["SAA"; fill("WPF11", grid_size); fill("WPF22", grid_size); fill("Smoothing", grid_size); fill("Windowing", grid_size)]

# WPF11 has the W_1 shift penalty with L1 distances and WPF22 the squared W_2 penalty with L2
# distances. Distances are between the years' relative yields, a number, so L1 and L2 agree.
L1(ξ, ζ) = norm(ξ - ζ, 1)
L2(ξ, ζ) = norm(ξ - ζ, 2)

effective_size(weights) = 1 / sum(abs2, weights)



# Terminal WPF weights for the cost matrix C and penalty λ, as in battery-firming-solar.jl.
function WPF_terminal_weights(C, λ)

        for tolerance in (1e-10, 1e-8, 1e-6, 1e-4)
                e = try interior_point_WPF(C, λ; tolerance = tolerance)[2] catch; continue end

                return e / sum(e)
        end
        error("WPF interior-point method stopped before convergence at every tolerance")
end

# Penalties of a WPF variant from where it keeps 1.5 effective years to where it keeps 95% of the
# pool, found by bisection on log λ, as in battery-firming-solar.jl.
function WPF_penalty_grid(weights_at, N)

        function bisect(target)
                low, high = log(1e-8), log(1e10)
                for _ in 1:22; middle = (low + high) / 2; effective_size(weights_at(exp(middle))) < target ? (low = middle) : (high = middle); end

                return exp((low + high) / 2)
        end

        return LogRange(bisect(1.5), bisect(0.95 * N), grid_size)
end

# Newey-West standard error of the mean of x.
function HAC_standard_error(x)

        n, lags = length(x), floor(Int, 4 * (length(x) / 100)^(2 / 9))
        variance = sum(abs2, x .- mean(x)) / n
        for lag in 1:lags; variance += 2 * (1 - lag / (lags + 1)) * sum((x[t] - mean(x)) * (x[t - lag] - mean(x)) for t in (lag + 1):n) / n; end

        return sqrt(variance / n)
end


# Regrets (test years × methods × penalties × 2) of yields x, on the yields and on the yields
# rescaled to the highest of the last reference_years yields before the test year. Every year with
# pool_years + reference_years yields before it is a test year. Before it the farmer commits q
# tonnes per hectare and earns 1 per tonne committed, and each tonne short of the commitment once
# the year's yield G is known costs a penalty p. Its profit q - p (q - G)^+ is largest in
# expectation at the smallest scenario yield whose cumulative weight reaches 1 / p, and its regret
# against committing G is (G - q)^+ + (p - 1) (q - G)^+. Smoothing and windowing weight a scenario
# by the yields between it and the decision.
function crop_regrets(x)

        best = [maximum(x[max(1, i - reference_years + 1):i]) for i in eachindex(x)]
        relative_yield = x ./ best
        test_years = collect((pool_years + reference_years + 1):length(x))

        last_pool = relative_yield[(test_years[end] - pool_years):(test_years[end] - 1)]
        WPF11_penalties = WPF_penalty_grid(λ -> WPF_terminal_weights(WPF_distance_matrix(last_pool, L1), λ), pool_years)
        WPF22_penalties = WPF_penalty_grid(λ -> WPF_terminal_weights(W2_squared_WPF_costs(last_pool, L2), λ), pool_years)

        regrets = fill(NaN, length(test_years), length(method_names), length(penalties), 2)
        for (test_index, test_year) in enumerate(test_years)

                scenario_years = (test_year - pool_years):(test_year - 1)
                years_ago = test_year - 1 .- scenario_years
                WPF11_costs, WPF22_costs = WPF_distance_matrix(relative_yield[scenario_years], L1), W2_squared_WPF_costs(relative_yield[scenario_years], L2)
                weights = [[fill(1 / pool_years, pool_years)];
                           [WPF_terminal_weights(WPF11_costs, λ) for λ in WPF11_penalties];
                           [WPF_terminal_weights(WPF22_costs, λ) for λ in WPF22_penalties];
                           [(1 - rate) .^ years_ago / sum((1 - rate) .^ years_ago) for rate in smoothing_rates];
                           [(years_ago .< max(window_length, 1)) / sum(years_ago .< max(window_length, 1)) for window_length in window_lengths]]

                # Commit with each method's weights on the scenarios as they are and rescaled.
                for (scenarios_index, scenarios) in enumerate((x[scenario_years], relative_yield[scenario_years] * best[test_year - 1]))

                        order = sortperm(scenarios)
                        for (method_index, w) in enumerate(weights), (penalty_index, penalty) in enumerate(penalties)
                                commitment = scenarios[order[findfirst(>=(1 / penalty - 1e-12), cumsum(w[order]))]]
                                regrets[test_index, method_index, penalty_index, scenarios_index] = max(x[test_year] - commitment, 0) + (penalty - 1) * max(commitment - x[test_year], 0)
                        end

                end
        end

        return test_years, regrets
end

# Regret of each method on the test years from tuning_years + 1 on, with the parameter of smallest
# mean regret over the earlier test years.
function tuned_regrets(R)

        scored = (tuning_years + 1):size(R, 1)

        return Dict(method => (columns = findall(==(method), method_names); [R[t, columns[argmin(vec(mean(R[1:(t - 1), columns], dims = 1)))]] for t in scored]) for method in unique(method_names))
end



# Series with enough yields, in order of country, crop and region.
series = []
for country in ["France", "Canada"]
        rows = CSV.File("data/crop-yields-$country.csv")
        for (crop, region) in unique(zip(rows.crop, rows.region))
                chosen = [row for row in rows if row.crop == crop && row.region == region]
                if length(chosen) >= minimum_years; push!(series, (country = country, crop = crop, region = region, years = [row.year for row in chosen], x = [row.yield for row in chosen])); end
        end
end

# Tuned regrets of every series, method, penalty and rescaling.
tuned = Vector{Any}(undef, length(series))
Threads.@threads :greedy for series_index in eachindex(series)
        test_years, regrets = crop_regrets(series[series_index].x)
        tuned[series_index] = (years = series[series_index].years[test_years[(tuning_years + 1):end]],
                               regrets = Dict((rescaled, penalty) => tuned_regrets(regrets[:, :, penalty_index, rescaled_index]) for (rescaled_index, rescaled) in enumerate((false, true)) for (penalty_index, penalty) in enumerate(penalties)))
end

# Results of each series. For each rescaling, penalty and method, the mean tuned regret, its change
# from SAA and from smoothing and the HAC t statistic over years of its difference from smoothing.
results = []
for (s, t) in zip(series, tuned), rescaled in (false, true), penalty in penalties, method in unique(method_names)
        regret = t.regrets[(rescaled, penalty)]
        difference = regret[method] .- regret["Smoothing"]
        push!(results, (country = s.country, crop = s.crop, region = s.region, rescaled = rescaled, penalty = penalty, method = method, regret = mean(regret[method]),
                        change_from_SAA = 100 * (mean(regret[method]) / mean(regret["SAA"]) - 1),
                        change_from_smoothing = 100 * (mean(regret[method]) / mean(regret["Smoothing"]) - 1),
                        t_statistic_against_smoothing = method == "Smoothing" ? NaN : mean(difference) / HAC_standard_error(difference),
                        first_scored_year = first(t.years), last_scored_year = last(t.years), scored_years = length(t.years)))
end
CSV.write("data/train-and-test-crop-yields.csv", results)

# Mean over the series of each crop of the regret in each year relative to the series' mean regret
# of SAA on its yields, for t statistics over years in tabulate-crop-yields.jl. Series of one crop
# share each year's weather, so they are not independent.
by_year = Dict()
for (s, t) in zip(series, tuned)
        for rescaled in (false, true), penalty in penalties, method in unique(method_names)
                scale = mean(t.regrets[(false, penalty)]["SAA"])
                for (year, regret) in zip(t.years, t.regrets[(rescaled, penalty)][method])
                        sum_and_count = get!(by_year, (s.country, s.crop, year, rescaled, penalty, method), [0.0, 0])
                        sum_and_count .+= (regret / scale, 1)
                end
        end
end
CSV.write("data/train-and-test-crop-yields-by-year.csv", sort([(country = key[1], crop = key[2], year = key[3], rescaled = key[4], penalty = key[5], method = key[6], relative_regret = value[1] / value[2], series = Int(value[2]))
                                                            for (key, value) in by_year], by = row -> (row.country, row.crop, row.year, row.rescaled, row.penalty, row.method)))
@printf("%d series, %d result rows\n", length(series), length(results))
