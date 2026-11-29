using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using IterTools, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")

# Trains and tests SAA, smoothing and WPF with the L1 norm out of sample against an oracle that
# knows the distribution P_t of each period's demand, as the mode shifts of the Table 2 process grow
# from 0 (stationary) to 20. Uses 3 dimensions with 1, 2 and 3 modes. Saves the results to data/train-and-test-nonstationarity-newsvendor.csv
# for plot-train-and-test-nonstationarity-newsvendor.jl.



dimensions = 3
Modes = 1:3
σ = 20  # Standard deviation of each mode in every dimension.
shift_sizes = [0, 10, 20]  # Standard deviations ρ of the mode shifts.

# Trajectories of periods periods each. Each period orders from all earlier demands of its
# trajectory with the parameter of smallest realized cost over the previous parameter tuning window.
# Costs are averaged over the last testing_periods periods.
trajectories = 100
periods = 150
testing_periods = 50
parameter_tuning_windows = [50]
testing_range = (periods - testing_periods + 1):periods
costed_range = (first(testing_range) - maximum(parameter_tuning_windows)):periods

# Small log-spaced parameter grids.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
smoothing_parameters = [0; LogRange(1e-3, 1, 10)]
WPF_parameters = [0; LogRange(1e-3, 1, 10); Inf]
L1(ξ, ζ) = norm(ξ - ζ, 1)



# Newsvendor loss with an underage and an overage cost for each dimension.
newsvendor_loss(order, demand, underage_costs, overage_costs) =
        sum(underage_costs[i] * max(demand[i] - order[i], 0) + overage_costs[i] * max(order[i] - demand[i], 0) for i in eachindex(order))

# Expected newsvendor loss of an order when demand is an equal mixture of normals with the given
# mode means and standard deviation s in every dimension. For one normal and z = (order[i] - μ[i]) / s
# the loss of dimension i is
#       s * (underage_costs[i] * (φ(z) - z * (1 - Φ(z))) + overage_costs[i] * (φ(z) + z * Φ(z))).
function expected_newsvendor_loss(order, means, s, underage_costs, overage_costs)

        loss = 0.0
        for i in eachindex(order), μ in means
                z = (order[i] - μ[i]) / s
                loss += s * (underage_costs[i] * (pdf(Normal(), z) - z * (1 - cdf(Normal(), z))) + overage_costs[i] * (pdf(Normal(), z) + z * cdf(Normal(), z))) / length(means)

        end

        return loss
end

# Order the smallest demand whose cumulative weight reaches the critical ratio
# underage_costs[i] / (underage_costs[i] + overage_costs[i]) in each dimension i. This is the
# newsvendor order of the weighted sample.
function newsvendor_order(demands, weights, underage_costs, overage_costs)

        order = zeros(length(demands[1]))
        for i in eachindex(order)
                q = underage_costs[i] / (underage_costs[i] + overage_costs[i])
                sorted = sortperm([demands[t][i] for t in eachindex(demands)])
                cumulative_weights = cumsum(weights[sorted])
                order[i] = demands[sorted[findfirst(>=(q * sum(weights)), cumulative_weights)]][i]

        end

        return order
end

# Newsvendor order of an equal mixture of normals with the given mode means and standard deviation s
# in every dimension, found by bisection on the distribution function of each dimension.
function mixture_newsvendor_order(means, s, underage_costs, overage_costs)

        order = zeros(length(means[1]))
        for i in eachindex(order)
                q = underage_costs[i] / (underage_costs[i] + overage_costs[i])
                lower, upper = minimum(μ[i] for μ in means) - 10 * s, maximum(μ[i] for μ in means) + 10 * s
                for _ in 1:100
                        middle = (lower + upper) / 2
                        if mean(cdf(Normal(μ[i], s), middle) for μ in means) < q; lower = middle; else upper = middle; end
                end
                order[i] = (lower + upper) / 2

        end

        return order
end

# Orders of each method for a demand history, one of its parameters and the costs of each dimension.
SAA_order(demands, _, underage_costs, overage_costs) = newsvendor_order(demands, ones(length(demands)), underage_costs, overage_costs)
smoothing_order(demands, α, underage_costs, overage_costs) = newsvendor_order(demands, smoothing_weights(demands, α, 0), underage_costs, overage_costs)
WPF_order(demands, λ, underage_costs, overage_costs) = newsvendor_order(demands, interior_point_WPF_weights(demands, λ, L1), underage_costs, overage_costs)

methods = [("SAA", SAA_order, [NaN]),
           ("Smoothing", smoothing_order, smoothing_parameters),
           ("WPF", WPF_order, WPF_parameters)]


# Demands, mode means and costs of every trajectory. The underage cost of each dimension of each
# trajectory is drawn uniformly from 3 to 9, and every overage cost is 1. The modes start at i *
# (100, ..., 100) for mode i. Each period draws its demand from a mode chosen uniformly at random
# and then shifts every mode by shift_size times a standard normal draw. Each trajectory has its own
# random numbers so that its draws are the same at every shift size.
function simulate(modes, shift_size)

        demands = [Vector{Vector{Float64}}(undef, periods) for _ in 1:trajectories]
        mode_means = [Vector{Vector{Vector{Float64}}}(undef, periods) for _ in 1:trajectories]
        underage_costs = [zeros(dimensions) for _ in 1:trajectories]
        overage_costs = [ones(dimensions) for _ in 1:trajectories]

        Threads.@threads for trajectory in 1:trajectories

                rng = Xoshiro(trajectory)
                underage_costs[trajectory] = rand(rng, 3:9, dimensions)
                μs = [fill(100.0 * i, dimensions) for i in 1:modes]

                for t in 1:periods
                        mode_means[trajectory][t] = copy.(μs)
                        demands[trajectory][t] = μs[rand(rng, 1:modes)] + σ * randn(rng, dimensions)
                        for i in eachindex(μs); μs[i] += shift_size * randn(rng, dimensions); end

                end
        end

        return demands, mode_means, underage_costs, overage_costs
end

# Realized and expected cost of every parameter of a method in every costed period of every
# trajectory. The order of period t uses demands 1 to t - 1. Its expected cost averages over the
# shift from P_{t-1} to P_t and then over the demand of P_t, so each mode is normal with the mean of
# period t - 1 and variance σ^2 + shift_size^2 in each dimension.
function period_costs(solve_for_order, parameters, demands, mode_means, underage_costs, overage_costs, shift_size)

        realized = [zeros(periods, length(parameters)) for _ in 1:trajectories]
        expected = [zeros(periods, length(parameters)) for _ in 1:trajectories]

        Threads.@threads for (t, trajectory) in collect(IterTools.product(costed_range, 1:trajectories))

                history = demands[trajectory][1:(t - 1)]
                costs = (underage_costs[trajectory], overage_costs[trajectory])
                for k in eachindex(parameters)
                        order = solve_for_order(history, parameters[k], costs...)
                        realized[trajectory][t, k] = newsvendor_loss(order, demands[trajectory][t], costs...)
                        expected[trajectory][t, k] = expected_newsvendor_loss(order, mode_means[trajectory][t - 1], sqrt(σ^2 + shift_size^2), costs...)
                end

        end

        return realized, expected
end

# Average expected testing cost of each trajectory with parameters tuned over each tuning window,
# and the parameter chosen most often.
function train_and_test(realized, expected, parameters)

        tuned = Dict()
        for window in parameter_tuning_windows
                costs, chosen_parameters = zeros(trajectories), []
                for trajectory in 1:trajectories, t in testing_range
                        k = argmin(vec(sum(realized[trajectory][(t - window):(t - 1), :], dims = 1)))
                        costs[trajectory] += expected[trajectory][t, k] / testing_periods
                        push!(chosen_parameters, parameters[k])
                end
                tuned[window] = (costs, StatsBase.mode(chosen_parameters))  # JuMP also exports a mode.

        end

        return tuned
end

# Average expected testing cost of each trajectory for an oracle that knows the distribution P_t of
# the demand of each period and orders its newsvendor order.
function oracle_costs(mode_means, underage_costs, overage_costs)

        costs = zeros(trajectories)
        Threads.@threads for trajectory in 1:trajectories
                for t in testing_range
                        order = mixture_newsvendor_order(mode_means[trajectory][t], σ, underage_costs[trajectory], overage_costs[trajectory])
                        costs[trajectory] += expected_newsvendor_loss(order, mode_means[trajectory][t], σ, underage_costs[trajectory], overage_costs[trajectory]) / testing_periods
                end

        end

        return costs
end



# Loop through every number of modes and shift size and save a row for the oracle and each method
# with each tuning window, with its percentage differences from the oracle and from smoothing paired
# by trajectory, after each setting.
results = []
for modes in Modes, shift_size in shift_sizes

        demands, mode_means, underage_costs, overage_costs = simulate(modes, shift_size)
        oracle = oracle_costs(mode_means, underage_costs, overage_costs)
        tuned = Dict(method => train_and_test(period_costs(solve_for_order, parameters, demands, mode_means, underage_costs, overage_costs, shift_size)..., parameters)
                     for (method, solve_for_order, parameters) in methods)

        for window in parameter_tuning_windows
                smoothing = tuned["Smoothing"][window][1]
                line = @sprintf("%d modes, shift size %4.1f, window %3d | oracle %.2f", modes, shift_size, window, mean(oracle))
                for (method, (costs, parameter)) in [("Oracle", (oracle, NaN)); [(method, tuned[method][window]) for (method, _, _) in methods]]
                        excess = 100 * (costs - oracle) / mean(oracle)
                        difference = 100 * (costs - smoothing) / mean(smoothing)
                        push!(results, (modes = modes, shift_size = shift_size, window = window, method = method, cost = mean(costs), cost_sem = sem(costs), parameter = string(parameter),
                                        excess = mean(excess), excess_sem = sem(excess), difference = mean(difference), difference_sem = sem(difference)))
                        if method != "Oracle"; line *= @sprintf(" | %s %+.1f ± %.1f%% at %s", method, mean(excess), sem(excess), parameter); end

                end
                println(line)

        end
        CSV.write("data/train-and-test-nonstationarity-newsvendor.csv", results)

end
