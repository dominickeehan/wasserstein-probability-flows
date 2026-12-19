using Random, Statistics, StatsBase
using LinearAlgebra
using IterTools, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("squared-WPF-weights.jl")
include("stock-returns-at-frequencies.jl")

# Trains and tests SAA, windowing, smoothing, WPF and W2² WPF out of sample on a newsvendor whose
# demand each month is the value of one of a few stock positions drawn at random, with the monthly
# returns of stock-returns-at-frequencies.jl. Saves the results to data/train-and-test-stock-values-newsvendor.csv.



Positions = [2, 3]  # Numbers of stock positions held in a repetition.
Cu = 4  # Underage cost.
Co = 1  # Overage cost.

# Each repetition holds 1 in each of its randomly drawn stocks from the start of January 2014. Each
# month one position is drawn uniformly at random and its value at the end of the month is the
# demand. Each month orders from all earlier demands with the parameter of smallest realized cost
# over the previous parameter tuning window. Costs are averaged over the testing months, which
# start in January 2019.
repetitions = 100
monthly_returns = frequencies["monthly"][2]
months = size(monthly_returns, 1)
parameter_tuning_window = 2 * 12
testing_range = (5 * 12 + 1):months
costed_range = (first(testing_range) - parameter_tuning_window):months

# Log-spaced parameter grids of 30 values. WPF measures the distance between two demands by the
# absolute difference of their logarithms, so that its penalty does not depend on the level the
# values have reached.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
windowing_parameters = unique(ceil.(Int, LogRange(1, months, 30)))
smoothing_parameters = LogRange(1e-3, 1, 30)
WPF_parameters = LogRange(1e-1, 1e3, 30)
W2_squared_WPF_parameters = LogRange(1e0, 1e4, 30)
log_distance(ξ, ζ) = abs(log(ξ) - log(ζ))



newsvendor_loss(order, demand) = Cu * max(demand - order, 0) + Co * max(order - demand, 0)

# Order the smallest demand whose cumulative weight reaches the critical ratio Cu / (Cu + Co). This
# is the newsvendor order of the weighted sample.
function newsvendor_order(demands, weights)

        sorted = sortperm(demands)
        cumulative_weights = cumsum(weights[sorted])

        return demands[sorted[findfirst(>=(Cu / (Cu + Co) * cumulative_weights[end]), cumulative_weights)]]
end

# WPF weights from the interior-point method, or from Ipopt in the rare solves where it stops early.
# costs holds the cost of moving mass between each pair of demands.
function solve_WPF_weights(demands, λ, costs)

        try
                return interior_point_WPF_weights(demands, λ, log_distance; distances = costs)
        catch
                return Ipopt_WPF_weights(demands, λ, log_distance; distances = costs)
        end

end

# Orders of each method for a demand history and one of its parameters.
SAA_order(demands, _) = newsvendor_order(demands, ones(length(demands)))
windowing_order(demands, s) = newsvendor_order(demands, windowing_weights(demands, s, 0))
smoothing_order(demands, α) = newsvendor_order(demands, smoothing_weights(demands, α, 0))
WPF_order(demands, λ) = newsvendor_order(demands, solve_WPF_weights(demands, λ, WPF_distance_matrix(demands, log_distance)))
W2_squared_WPF_order(demands, λ) = newsvendor_order(demands, solve_WPF_weights(demands, λ, W2_squared_WPF_costs(demands, log_distance)))

methods = [("SAA", SAA_order, [NaN]),
           ("Windowing", windowing_order, windowing_parameters),
           ("Smoothing", smoothing_order, smoothing_parameters),
           ("WPF", WPF_order, WPF_parameters),
           ("W2² WPF", W2_squared_WPF_order, W2_squared_WPF_parameters)]


# Values of the positions, the position drawn each month and the demands of every repetition. Each
# repetition has its own random numbers.
function simulate(positions)

        values = [zeros(months, positions) for _ in 1:repetitions]
        drawn = [zeros(Int, months) for _ in 1:repetitions]
        demands = [zeros(months) for _ in 1:repetitions]

        for repetition in 1:repetitions

                rng = Xoshiro(repetition)
                stocks = randperm(rng, size(monthly_returns, 2))[1:positions]
                values[repetition] = cumprod(1 .+ monthly_returns[:, stocks], dims = 1)
                drawn[repetition] = rand(rng, 1:positions, months)
                demands[repetition] = [values[repetition][t, drawn[repetition][t]] for t in 1:months]

        end

        return values, drawn, demands
end

# Realized and expected cost of every parameter of a method in every costed month of every
# repetition. The order of month t uses demands 1 to t - 1. Its expected cost averages over the
# position drawn in month t.
function period_costs(solve_for_order, parameters, values, demands)

        realized = [zeros(months, length(parameters)) for _ in 1:repetitions]
        expected = [zeros(months, length(parameters)) for _ in 1:repetitions]

        Threads.@threads for (t, repetition) in collect(IterTools.product(costed_range, 1:repetitions))

                history = demands[repetition][1:(t - 1)]
                for k in eachindex(parameters)
                        order = solve_for_order(history, parameters[k])
                        realized[repetition][t, k] = newsvendor_loss(order, demands[repetition][t])
                        expected[repetition][t, k] = mean(newsvendor_loss(order, value) for value in values[repetition][t, :])
                end

        end

        return realized, expected
end

# Expected cost of each testing month (rows) of each repetition (columns) with the parameter of
# smallest realized cost over the previous parameter tuning window, and the parameter chosen most often.
function train_and_test(realized, expected, parameters)

        costs, chosen_parameters = zeros(length(testing_range), repetitions), []
        for repetition in 1:repetitions, (month, t) in enumerate(testing_range)
                k = argmin(vec(sum(realized[repetition][(t - parameter_tuning_window):(t - 1), :], dims = 1)))
                costs[month, repetition] = expected[repetition][t, k]
                push!(chosen_parameters, parameters[k])
        end

        return costs, StatsBase.mode(chosen_parameters)  # JuMP also exports a mode.
end

# Expected cost of each testing month of each repetition for two comparators that know more than
# the methods. The oracle knows the values of every position in month t. The labelled comparator
# knows which position each earlier demand came from and orders from the latest demand of each position.
function comparator_costs(values, drawn, demands)

        oracle, labelled = zeros(length(testing_range), repetitions), zeros(length(testing_range), repetitions)
        for repetition in 1:repetitions, (month, t) in enumerate(testing_range)

                current = values[repetition][t, :]
                order = newsvendor_order(current, ones(length(current)))
                oracle[month, repetition] = mean(newsvendor_loss(order, value) for value in current)

                latest = [demands[repetition][findlast(==(position), drawn[repetition][1:(t - 1)])] for position in unique(drawn[repetition][1:(t - 1)])]
                order = newsvendor_order(latest, ones(length(latest)))
                labelled[month, repetition] = mean(newsvendor_loss(order, value) for value in current)

        end

        return oracle, labelled
end

# Standard error of the mean of a monthly series with autocorrelation up to three months (Newey and
# West, doi:10.2307/1913610). The repetitions share the same months, so differences between methods
# are averaged over repetitions first and their standard error is taken over months.
function monthly_standard_error(series; lags = 3)

        n, centred = length(series), series .- mean(series)
        variance = sum(abs2, centred) / n
        for lag in 1:lags; variance += 2 * (1 - lag / (lags + 1)) * sum(centred[(lag + 1):n] .* centred[1:(n - lag)]) / n; end

        return sqrt(variance / n)
end

# Percentage difference of the average cost of a method from that of a comparator, its standard
# error over months, and the number of repetitions in which the method has the smaller average cost.
function compare(costs, comparator)

        monthly_difference = vec(mean(costs - comparator, dims = 2))
        wins = count(mean(costs[:, repetition]) < mean(comparator[:, repetition]) for repetition in 1:repetitions)

        return 100 * mean(monthly_difference) / mean(comparator), 100 * monthly_standard_error(monthly_difference) / mean(comparator), wins
end



# Loop through every number of positions and save a row for each comparator and method, with its
# percentage differences from SAA and from smoothing, after each setting. Costs are in units of the
# average cost of SAA in the same repetition, so that every repetition counts equally whatever the
# values its positions reach.
results = []
for positions in Positions

        values, drawn, demands = simulate(positions)
        oracle, labelled = comparator_costs(values, drawn, demands)
        tuned = Dict(method => train_and_test(period_costs(solve_for_order, parameters, values, demands)..., parameters)
                     for (method, solve_for_order, parameters) in methods)
        scale = mean(tuned["SAA"][1], dims = 1)
        SAA, smoothing = tuned["SAA"][1] ./ scale, tuned["Smoothing"][1] ./ scale

        println("$positions positions")
        for (method, (costs, parameter)) in [("Oracle", (oracle, NaN)); ("Labelled", (labelled, NaN)); [(method, tuned[method]) for (method, _, _) in methods]]
                costs = costs ./ scale
                against_SAA, against_SAA_error, _ = compare(costs, SAA)
                against_smoothing, against_smoothing_error, wins = compare(costs, smoothing)
                push!(results, (positions = positions, method = method, cost = mean(costs), parameter = string(parameter),
                                against_SAA = against_SAA, against_SAA_error = against_SAA_error,
                                against_smoothing = against_smoothing, against_smoothing_error = against_smoothing_error, repetitions_below_smoothing = wins))
                @printf("  %-9s %+6.1f ± %.1f%% against SAA | %+5.1f ± %.1f%% against smoothing, below it in %3d of %d repetitions | parameter %s\n",
                        method, against_SAA, against_SAA_error, against_smoothing, against_smoothing_error, wins, repetitions, parameter)

        end
        CSV.write("data/train-and-test-stock-values-newsvendor.csv", results)

end
