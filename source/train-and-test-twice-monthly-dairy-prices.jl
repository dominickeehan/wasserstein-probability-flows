using LinearAlgebra, Statistics, StatsBase, CSV, Serialization, Printf

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("dairy-price-forecastings.jl")

# Tests WPF against SAA on forecasts of the next log prices in data/dairy-prices-twice-monthly.csv, as
# in train-and-test-dairy-prices.jl but with both prices of every month instead of the first. Each
# period adds its prices to the observations, and every method forecasts the next prices with an AR(1)
# model fitted by least squares weighted over the past pairs of consecutive prices. SAA weights every
# pair uniformly. Saves the loss of every parameter in every period to data/dairy-price-losses.jls and
# resumes from it, and saves the result of every design to data/train-and-test-dairy-prices-designs.csv.
# The monthly series (the first price of each month, identical to data/dairy-prices.csv) is run alongside
# as a reference.



# Log prices of the five products twice a month from June 2010 to May 2024, and the first of each month.
# The file runs to May 2026 (see data/dairy-data-source.md). BMP repeats the price of the first auction
# of the month at half of the second auctions, so the twice-monthly series without BMP is run too.
data = CSV.File("data/dairy-prices-twice-monthly.csv")
dates = ["$(row.Date) $(row.Auction)" for row in data]
last_period = findfirst(==("May-24 2"), dates)
twice_monthly_prices = [log.(Float64.([row.AMF, row.BUT, row.BMP, row.SMP, row.WMP])) for row in data][1:last_period]
dates = dates[1:last_period]
all_series = Dict("twice monthly" => (prices = twice_monthly_prices, dates = dates, periods_per_year = 24),
                  "twice monthly without BMP" => (prices = [p[[1, 2, 4, 5]] for p in twice_monthly_prices], dates = dates, periods_per_year = 24),
                  "monthly" => (prices = twice_monthly_prices[1:2:end], dates = dates[1:2:end], periods_per_year = 12))

# WPF parameters from where WPF puts all weight on the last pair to where it weights every pair
# uniformly, ten to a decade, with 0 and Inf (SAA).
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
parameters = [0; LogRange(1, 1e4, 41); Inf]
SAA_index = length(parameters)
L1(ξ_i, ξ_j) = norm(ξ_i[1] - ξ_j[1], 1) + norm(ξ_i[2] - ξ_j[2], 1)
loss_function(x, ξ) = norm(x - ξ, 2)^2
first_forecast = 13
path = "data/dairy-price-losses.jls"



# Loss of every parameter in every period from first_forecast on. A weighted fit that fails because
# almost all weight is on one pair gets an infinite loss.
function solve_WPF_weights(pairs, λ, distances)

        try
                return interior_point_WPF_weights(pairs, λ, L1; distances = distances)
        catch
                return Ipopt_WPF_weights(pairs, λ, L1; distances = distances)
        end

end

if isfile(path)
        losses = deserialize(path)
else
        losses = Dict()
        for (name, series) in all_series

                prices = series.prices
                all_pairs = [[prices[i], prices[i + 1]] for i in 1:(length(prices) - 1)]
                all_distances = WPF_distance_matrix(all_pairs, L1)
                L = fill(NaN, length(prices), length(parameters))
                Threads.@threads :greedy for τ in reverse(first_forecast:length(prices))
                        samples, pairs, distances = prices[1:(τ - 1)], all_pairs[1:(τ - 2)], all_distances[1:(τ - 2), 1:(τ - 2)]
                        for k in eachindex(parameters)
                                L[τ, k] = try
                                        μ, A = fit_weighted_AR1_model(samples, solve_WPF_weights(pairs, parameters[k], distances))
                                        loss_function(μ + A * samples[end], prices[τ])
                                catch
                                        Inf
                                end
                        end

                end
                losses[name] = replace(L, NaN => Inf)
                losses[name][1:(first_forecast - 1), :] .= NaN

        end
        serialize(path, losses)
end



# A design tests from the period at test_start (a share of the series) to the end. Each testing
# period uses the parameter of smallest total loss over the previous tuning_window years (rolling) or
# over every earlier period (expanding), unless that loss is not smaller than the loss of SAA by the
# margin, when it uses SAA. The grid uses every parameter or every other one, with 0 and Inf.
test_starts = [0.25, 0.5, 0.75]
tuning_windows = [0.5, 1, 2, 3, 4, Inf]
margins = [0, 0.05]
grids = Dict("full" => 1:SAA_index, "half" => [1:2:(SAA_index - 1); SAA_index])
pct(δ, base) = 100 * δ / base

results = []
for (name, series) in all_series, test_start in test_starts, tuning_window in tuning_windows, margin in margins, (grid, indices) in grids

        L = losses[name]
        first_test = ceil(Int, test_start * length(series.prices)) + 1
        testing_periods = first_test:length(series.prices)
        W = isinf(tuning_window) ? Inf : round(Int, tuning_window * series.periods_per_year)
        if !isinf(W) && first_test - W < first_forecast; continue; end

        chosen = map(testing_periods) do τ
                tuning_losses = vec(sum(L[(isinf(W) ? first_forecast : τ - W):(τ - 1), :], dims = 1))
                best = indices[argmin(tuning_losses[indices])]
                tuning_losses[best] < (1 - margin) * tuning_losses[SAA_index] ? best : SAA_index
        end
        WPF_losses = [L[τ, k] for (τ, k) in zip(testing_periods, chosen)]
        SAA_losses = L[testing_periods, SAA_index]
        push!(results, (series = name, test_start = test_start, first_test = series.dates[first_test], tuning_window = tuning_window, margin = margin, grid = grid,
                        testing_periods = length(testing_periods), WPF_loss = mean(WPF_losses), SAA_loss = mean(SAA_losses),
                        difference = pct(mean(WPF_losses) - mean(SAA_losses), mean(SAA_losses)), difference_sem = pct(sem(WPF_losses - SAA_losses), mean(SAA_losses)),
                        SAA_share = mean(chosen .== SAA_index), median_parameter = median(parameters[chosen]),
                        yearly_differences = [pct(sum(WPF_losses[r] - SAA_losses[r]), sum(SAA_losses[r])) for r in Iterators.partition(eachindex(testing_periods), series.periods_per_year)]))

end
CSV.write("data/train-and-test-dairy-prices-designs.csv", [Base.structdiff(row, (; yearly_differences = nothing)) for row in results])



# Print every design of each series, and the difference of each fixed parameter from SAA over each
# testing period in hindsight.
for name in ["twice monthly", "twice monthly without BMP", "monthly"]

        println("\n$name: WPF against SAA (negative is better than SAA)")
        for row in sort([row for row in results if row.series == name], by = row -> (row.test_start, row.tuning_window, row.margin, row.grid))
                @printf("  test from %-9s (%3d periods)  tuning %-4s  margin %2.0f%%  grid %-4s | %+6.2f ± %.2f%%  SAA chosen %3.0f%%  median λ %7.1f | by year %s\n",
                        row.first_test, row.testing_periods, isinf(row.tuning_window) ? "all" : "$(row.tuning_window)y", 100 * row.margin, row.grid,
                        row.difference, row.difference_sem, 100 * row.SAA_share, row.median_parameter, join([@sprintf("%+.0f", d) for d in row.yearly_differences], " "))
        end

        L = losses[name]
        for test_start in test_starts
                testing_periods = (ceil(Int, test_start * size(L, 1)) + 1):size(L, 1)
                fixed = [pct(mean(L[testing_periods, k]) - mean(L[testing_periods, SAA_index]), mean(L[testing_periods, SAA_index])) for k in eachindex(parameters)]
                @printf("  fixed λ in hindsight from %s: best %+.2f%% at λ = %.1f | λ = 1, 10, 100, 1000: %s\n", all_series[name].dates[testing_periods[1]], minimum(fixed), parameters[argmin(fixed)],
                        join([@sprintf("%+.1f%%", fixed[argmin(abs.(parameters .- λ))]) for λ in [1, 10, 100, 1000]], " "))
        end

end
