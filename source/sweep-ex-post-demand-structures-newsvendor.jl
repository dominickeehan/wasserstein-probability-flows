using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using IterTools, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("demand-structures.jl")

# Ex-post costs of windowing, smoothing and WPF with the L1 and L2 norms on the mixtures of
# demand-structures.jl, whose modes are correlated, elongated, of different widths, laid out
# differently, shifted in other directions or changing shape, at speeds of change from stationary
# upwards. Saves the results to data/ex-post-demand-structures.csv.



# Constant costs keep the newsvendor loss fast over the 10,000 future samples.
const Cu = 4  # Underage cost.
const Co = 1  # Overage cost.

Dimensions = [3, 10]
Modes = [1, 2, 3, 5, 10]
speeds = [0, 1/6, 1/4, 1/3, 1/2, 2/3, 1, 3/2, 2, 3, 4, 6]  # Stationary at 0 and as in the Table 2 script at 1.
history_length = 100
repetitions = 100
number_of_future_samples = 10000

LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
windowing_parameters = unique(ceil.(Int, LogRange(1, history_length, 30)))
smoothing_parameters = [0; LogRange(1e-4, 1, 30)]
WPF_parameters = [[0]; LogRange(1e-4, 1e0, 40); Inf]  # Down to 1e-4 for the fastest speeds in 10 dimensions.
L1(ξ, ζ) = norm(ξ - ζ, 1)
L2(ξ, ζ) = norm(ξ - ζ, 2)



# Order the smallest demand whose cumulative weight reaches the critical ratio Cu / (Cu + Co) in
# each dimension. This is the newsvendor order of the weighted sample.
function newsvendor_order(demands, weights)

        q = Cu / (Cu + Co)
        order = zeros(length(demands[1]))
        for i in eachindex(order)
                sorted = sortperm([demands[t][i] for t in eachindex(demands)])
                cumulative_weights = cumsum(weights[sorted])
                order[i] = demands[sorted[findfirst(>=(q * sum(weights)), cumulative_weights)]][i]

        end

        return order
end

# Average newsvendor loss of an order over the columns of future_demands.
function average_newsvendor_loss(order, future_demands)

        loss = 0.0
        for j in axes(future_demands, 2), i in eachindex(order)
                loss += Cu * max(future_demands[i, j] - order[i], 0) + Co * max(order[i] - future_demands[i, j], 0)
        end

        return loss / size(future_demands, 2)
end


# Demand histories and future demands of every repetition. Repetition r draws from Xoshiro(r) in
# every setting. The future demands are of period history_length + 2 as in the Table 2 script,
# which shifts the mode means once more after the history for each future sample.
function simulate(structure, dimensions, K)

        demands = [Vector{Vector{Float64}}(undef, history_length) for _ in 1:repetitions]
        future_demands = [zeros(dimensions, number_of_future_samples) for _ in 1:repetitions]

        Threads.@threads for repetition in 1:repetitions

                rng = Xoshiro(repetition)
                means, noise_factors, shift_factors, weights = layout(rng, structure, K, dimensions)

                for t in 1:history_length
                        demands[repetition][t] = demand(rng, structure, means, noise_factors, weights)
                        means, noise_factors = next_period(rng, structure, means, noise_factors, shift_factors)

                end

                for j in 1:number_of_future_samples
                        future_demands[repetition][:, j] = demand(rng, structure, next_period(rng, structure, means, noise_factors, shift_factors)..., weights)
                end
        end

        return demands, future_demands
end


# Cost of each repetition for the parameter of smallest average cost over all repetitions (ex post),
# and that parameter.
function ex_post(solve_for_weights, parameters, distance_function, demands, future_demands)

        costs = zeros(repetitions, length(parameters))
        Threads.@threads for (k, repetition) in collect(IterTools.product(eachindex(parameters), 1:repetitions))
                order = newsvendor_order(demands[repetition], solve_for_weights(demands[repetition], parameters[k], distance_function))
                costs[repetition, k] = average_newsvendor_loss(order, future_demands[repetition])
        end
        best = argmin(vec(mean(costs, dims = 1)))

        return costs[:, best], parameters[best]
end



# Loop through every structure, speed, number of dimensions and number of modes, and save a row for
# the oracle and each method with its percentage difference from smoothing after each setting. The
# oracle orders the newsvendor order of the future demands themselves.
results = []
for (name, level, structure) in structures, speed in speeds, dimensions in Dimensions, modes in Modes

        demands, future_demands = simulate(merge(structure, (speed = speed,)), dimensions, modes)
        oracle_costs = [average_newsvendor_loss(newsvendor_order(collect(eachcol(future_demands[repetition])), ones(number_of_future_samples)), future_demands[repetition]) for repetition in 1:repetitions]
        windowing_costs, windowing_parameter = ex_post(windowing_weights, windowing_parameters, 0, demands, future_demands)
        smoothing_costs, smoothing_parameter = ex_post(smoothing_weights, smoothing_parameters, 0, demands, future_demands)
        WPF_L1_costs, WPF_L1_parameter = ex_post(interior_point_WPF_weights, WPF_parameters, L1, demands, future_demands)
        WPF_L2_costs, WPF_L2_parameter = ex_post(interior_point_WPF_weights, WPF_parameters, L2, demands, future_demands)

        line = @sprintf("%-20s %-8s speed %4.2f %2d dimensions %2d modes | smoothing %.1f", name, level, speed, dimensions, modes, mean(smoothing_costs))
        for (method, costs, parameter) in [("Oracle", oracle_costs, NaN),
                                           ("Windowing", windowing_costs, windowing_parameter),
                                           ("Smoothing", smoothing_costs, smoothing_parameter),
                                           ("WPF L1", WPF_L1_costs, WPF_L1_parameter),
                                           ("WPF L2", WPF_L2_costs, WPF_L2_parameter)]
                difference = 100 * (costs - smoothing_costs) / mean(smoothing_costs)
                push!(results, (structure = name, level = level, speed = speed, dimensions = dimensions, modes = modes, method = method,
                                cost = mean(costs), cost_sem = sem(costs), parameter = float(parameter),
                                difference = mean(difference), difference_sem = sem(difference)))
                if method != "Smoothing"; line *= @sprintf(" | %s %+.1f ± %.1f%% at %.3g", method, mean(difference), sem(difference), parameter); end

        end
        println(line)
        CSV.write("data/ex-post-demand-structures.csv", results)

end
