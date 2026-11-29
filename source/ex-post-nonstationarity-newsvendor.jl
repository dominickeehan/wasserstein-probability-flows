using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using IterTools, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")

# Ex-post costs of SAA, smoothing and WPF with the L1 norm against an oracle that knows the
# distribution P_{T+1} of the next demand, as the mode shifts of the Table 2 process grow from 0
# (stationary) to 20. Uses 3 dimensions with 1, 2 and 3 modes. Saves the results to
# data/ex-post-nonstationarity-newsvendor.csv for plot-ex-post-nonstationarity-newsvendor.jl.



dimensions = 3
Modes = 1:3
σ = 20  # Standard deviation of each mode in every dimension.
shift_sizes = [0, 10, 20]  # Standard deviations ρ of the mode shifts.

# Repetitions of a history of T demands. Each method orders for period T + 1 with the parameter of
# smallest average expected cost over all repetitions (ex post).
repetitions = 300
T = 150

# Log-spaced parameter grids of 30 values over 3 orders of magnitude around the parameters chosen.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
smoothing_parameters = [0; LogRange(1e-3, 1, 30)]
WPF_parameters = [0; LogRange(1e-3, 1, 30); Inf]
L1(ξ, ζ) = norm(ξ - ζ, 1)

# Indices of the smallest and largest positive finite value of each grid.
grid_edges = Dict("Smoothing" => [2, length(smoothing_parameters)], "WPF" => [2, length(WPF_parameters) - 1])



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


# Demands, mode means and costs of every repetition. The underage cost of each dimension of each
# repetition is drawn uniformly from 3 to 9, and every overage cost is 1. Mode i starts at
# i * (100, ..., 100). Each period draws its demand from a mode chosen uniformly at random
# and then shifts every mode by shift_size times a standard normal draw. Each repetition has its own
# random numbers so that its draws are the same at every shift size.
function simulate(modes, shift_size)

        demands = [Vector{Vector{Float64}}(undef, T) for _ in 1:repetitions]
        mode_means = [Vector{Vector{Vector{Float64}}}(undef, T + 1) for _ in 1:repetitions]
        underage_costs = [zeros(dimensions) for _ in 1:repetitions]
        overage_costs = [ones(dimensions) for _ in 1:repetitions]

        Threads.@threads for repetition in 1:repetitions

                rng = Xoshiro(repetition)
                underage_costs[repetition] = rand(rng, 3:9, dimensions)
                μs = [fill(100.0 * i, dimensions) for i in 1:modes]

                for t in 1:T
                        mode_means[repetition][t] = copy.(μs)
                        demands[repetition][t] = μs[rand(rng, 1:modes)] + σ * randn(rng, dimensions)
                        for i in eachindex(μs); μs[i] += shift_size * randn(rng, dimensions); end

                end
                mode_means[repetition][T + 1] = copy.(μs)

        end

        return demands, mode_means, underage_costs, overage_costs
end

# Expected cost of every parameter of a method in every repetition. The order uses demands 1 to T.
# Its expected cost averages over the shift from P_T to P_{T+1} and then over the demand of P_{T+1},
# so each mode is normal with the mean of period T and variance σ^2 + shift_size^2 in each dimension.
function expected_costs(solve_for_order, parameters, demands, mode_means, underage_costs, overage_costs, shift_size)

        costs = zeros(repetitions, length(parameters))
        Threads.@threads for (k, repetition) in collect(IterTools.product(eachindex(parameters), 1:repetitions))
                order = solve_for_order(demands[repetition], parameters[k], underage_costs[repetition], overage_costs[repetition])
                costs[repetition, k] = expected_newsvendor_loss(order, mode_means[repetition][T], sqrt(σ^2 + shift_size^2), underage_costs[repetition], overage_costs[repetition])
        end

        return costs
end

# Expected cost of each repetition for the parameter of smallest average expected cost over all
# repetitions (ex post), that parameter and its index in the grid.
function ex_post(costs, parameters)

        best = argmin(vec(mean(costs, dims = 1)))

        return costs[:, best], parameters[best], best
end

# Expected cost of each repetition for an oracle that knows the distribution P_{T+1} of the next
# demand and orders its newsvendor order.
function oracle_costs(mode_means, underage_costs, overage_costs)

        costs = zeros(repetitions)
        Threads.@threads for repetition in 1:repetitions
                order = mixture_newsvendor_order(mode_means[repetition][T + 1], σ, underage_costs[repetition], overage_costs[repetition])
                costs[repetition] = expected_newsvendor_loss(order, mode_means[repetition][T + 1], σ, underage_costs[repetition], overage_costs[repetition])
        end

        return costs
end



# Loop through every number of modes and shift size and save a row for the oracle and each method
# with its percentage differences from the oracle and from smoothing paired by repetition, after
# each setting. Parameters chosen at either end of their grid are marked in the printout.
results = []
for modes in Modes, shift_size in shift_sizes

        demands, mode_means, underage_costs, overage_costs = simulate(modes, shift_size)
        oracle = oracle_costs(mode_means, underage_costs, overage_costs)
        chosen = Dict(method => ex_post(expected_costs(solve_for_order, parameters, demands, mode_means, underage_costs, overage_costs, shift_size), parameters)
                      for (method, solve_for_order, parameters) in methods)

        smoothing = chosen["Smoothing"][1]
        line = @sprintf("%d modes, shift size %4.1f | oracle %.2f", modes, shift_size, mean(oracle))
        for (method, (costs, parameter, index)) in [("Oracle", (oracle, NaN, 0)); [(method, chosen[method]) for (method, _, _) in methods]]
                excess = 100 * (costs - oracle) / mean(oracle)
                difference = 100 * (costs - smoothing) / mean(smoothing)
                push!(results, (modes = modes, shift_size = shift_size, method = method, cost = mean(costs), cost_sem = sem(costs), parameter = string(parameter),
                                excess = mean(excess), excess_sem = sem(excess), difference = mean(difference), difference_sem = sem(difference)))
                edge = index in get(grid_edges, method, Int[]) ? " (grid edge)" : ""
                if method != "Oracle"; line *= @sprintf(" | %s %.1f%% of oracle, %+.1f ± %.1f%% vs smoothing at %.3g%s", method, 100 * mean(oracle) / mean(costs), mean(difference), sem(difference), parameter, edge); end

        end
        println(line)
        CSV.write("data/ex-post-nonstationarity-newsvendor.csv", results)

end
