using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using IterTools, ProgressBars, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("demand-processes.jl")

# Trains and tests windowing, smoothing and WPF with the L1 norm out of sample on some demand
# processes of demand-processes.jl, as train-and-test-multi-modal-and-multi-dimensional-newsvendor.jl
# does on the base process. Saves the results to data/train-and-test-demand-processes.csv.



# Constant costs keep the newsvendor loss fast.
const Cu = 4  # Underage cost.
const Co = 1  # Overage cost.

# Processes to train and test on, by name and level, and their numbers of dimensions and modes.
settings = [("Base", "", 3, 3),
            ("Trend", "δ = 5", 3, 3),
            ("Opposing trends", "δ = ±5", 3, 3),
            ("Trend", "δ = 5", 10, 3),
            ("Opposing trends", "δ = ±5", 10, 5),
            ("Opposing trends", "δ = ±5", 10, 10)]

# Trajectories of periods periods each. Periods 1 to periods - testing_periods are for warm up and
# training, and each testing period uses the parameter of smallest realized cost over the previous
# parameter tuning window, as in the dairy and stock scripts (which use 24 periods). The expected
# cost of each period is the average over number_of_future_samples draws of its demand.
trajectories = 30
periods = 250
testing_periods = 100
parameter_tuning_windows = [24, 100]
number_of_future_samples = 1000

LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
L1(ξ, ζ) = norm(ξ - ζ, 1)
methods = [("Windowing", windowing_weights, unique(ceil.(Int, LogRange(1, periods, 30))), 0),
           ("Smoothing", smoothing_weights, [[0]; LogRange(1e-4, 1, 30)], 0),
           ("WPF L1", interior_point_WPF_weights, [[0]; LogRange(1e-3, 1e0, 30); Inf], L1)]

testing_range = (periods - testing_periods + 1):periods
costed_range = (first(testing_range) - maximum(parameter_tuning_windows)):periods



newsvendor_loss(order, demand) =
        sum(Cu * max(demand[i] - order[i], 0) + Co * max(order[i] - demand[i], 0) for i in eachindex(order))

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

# Demand of every period of every trajectory, and number_of_future_samples further draws of the
# demand of each costed period. Trajectory r draws from Xoshiro(r).
function simulate(process, dimensions, K)

        demands = [Vector{Vector{Float64}}(undef, periods) for _ in 1:trajectories]
        future_demands = [Dict{Int, Vector{Vector{Float64}}}() for _ in 1:trajectories]

        Threads.@threads for trajectory in 1:trajectories

                rng = Xoshiro(trajectory)
                starts = [fill(100.0 * k, dimensions) for k in 1:K]
                means, regimes, logits = starts, zeros(Int, K), log.(process.w(K))

                for t in 1:periods
                        demands[trajectory][t] = demand(rng, process, t, means, regimes, logits)
                        if t in costed_range; future_demands[trajectory][t] = [demand(rng, process, t, means, regimes, logits) for _ in 1:number_of_future_samples]; end
                        means, regimes, logits = next_period(rng, process, starts, means, regimes, logits)

                end
        end

        return demands, future_demands
end

# Realized and expected cost of every parameter in every costed period of every trajectory. Each
# period orders from the weights of all earlier demands of its trajectory.
function period_costs(solve_for_weights, parameters, distance_function, demands, future_demands)

        realized = [zeros(periods, length(parameters)) for _ in 1:trajectories]
        expected = [zeros(periods, length(parameters)) for _ in 1:trajectories]

        Threads.@threads for (t, trajectory) in ProgressBar(collect(IterTools.product(costed_range, 1:trajectories)))

                history = demands[trajectory][1:t-1]

                for k in eachindex(parameters)
                        order = newsvendor_order(history, solve_for_weights(history, parameters[k], distance_function))
                        realized[trajectory][t, k] = newsvendor_loss(order, demands[trajectory][t])
                        expected[trajectory][t, k] = mean(newsvendor_loss(order, future_demand) for future_demand in future_demands[trajectory][t])
                end

        end

        return realized, expected
end

# Average expected testing cost of each trajectory with parameters tuned out of sample over each
# tuning window and their median, and the cost of the best single parameter chosen in hindsight over
# all trajectories (ex post) and that parameter.
function train_and_test(realized, expected, parameters)

        tuned = Dict()
        for window in parameter_tuning_windows
                costs, chosen_parameters = zeros(trajectories), []
                for trajectory in 1:trajectories, t in testing_range
                        k = argmin(vec(sum(realized[trajectory][(t - window):(t - 1), :], dims = 1)))
                        costs[trajectory] += expected[trajectory][t, k] / testing_periods
                        push!(chosen_parameters, parameters[k])
                end
                tuned[window] = (costs, median(chosen_parameters))

        end

        ex_post_index = argmin([mean(mean(expected[trajectory][testing_range, k]) for trajectory in 1:trajectories) for k in eachindex(parameters)])
        tuned["ex post"] = ([mean(expected[trajectory][testing_range, ex_post_index]) for trajectory in 1:trajectories], parameters[ex_post_index])

        return tuned
end



# Loop through every setting and save a row for each method and tuning window with its percentage
# difference from smoothing, paired by trajectory, after each setting.
results = []
for (name, level, dimensions, modes) in settings

        process = processes[findfirst(p -> p[1] == name && p[2] == level, processes)][3]
        demands, future_demands = simulate(process, dimensions, modes)
        tuned = Dict(method => train_and_test(period_costs(solve_for_weights, parameters, distance_function, demands, future_demands)..., parameters)
                     for (method, solve_for_weights, parameters, distance_function) in methods)

        for window in [parameter_tuning_windows; "ex post"]
                smoothing_costs = tuned["Smoothing"][window][1]
                line = @sprintf("%-19s %-8s %2d dimensions %2d modes, %-7s | smoothing %.1f", name, level, dimensions, modes, window, mean(smoothing_costs))
                for (method, _, _, _) in methods
                        costs, parameter = tuned[method][window]
                        difference = 100 * (costs - smoothing_costs) / mean(smoothing_costs)
                        push!(results, (process = name, level = level, dimensions = dimensions, modes = modes, window = string(window), method = method,
                                        cost = mean(costs), cost_sem = sem(costs), parameter = float(parameter),
                                        difference = mean(difference), difference_sem = sem(difference)))
                        if method != "Smoothing"; line *= @sprintf(" | %s %+.1f ± %.1f%% at %.3g", method, mean(difference), sem(difference), parameter); end

                end
                println(line)

        end
        CSV.write("data/train-and-test-demand-processes.csv", results)

end
