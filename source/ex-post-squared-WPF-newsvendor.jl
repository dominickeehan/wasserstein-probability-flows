using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using IterTools, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("squared-WPF-weights.jl")

# Ex-post costs of smoothing, WPF with the L1 norm and WPF with the W_2^2 penalty and the L2 norm of
# squared-WPF-weights.jl on the process of ex-post-nonstationarity-newsvendor.jl, with an underage
# cost of 4. Saves the results to data/ex-post-squared-WPF-newsvendor-$(dimensions)-dimensions.csv.
# Run as julia source/ex-post-squared-WPF-newsvendor.jl 3 for 3 dimensions.



dimensions = parse(Int, ARGS[1])
Modes = 1:3
σ = 20  # Standard deviation of each mode in every dimension.
shift_sizes = [10, 20]  # Standard deviations ρ of the mode shifts.

# Repetitions of a history of T demands. Each method orders for period T + 1 with the parameter of
# smallest average expected cost over all repetitions (ex post).
repetitions = 300
T = 100

# Underage cost of every dimension. Every overage cost is 1.
underage_cost = 4

# Log-spaced parameter grids of 30 values over 3 orders of magnitude around the parameters chosen.
# The WPF grid scales with 3 / dimensions as its best parameter falls in proportion to the L1
# distances, which grow with the dimension. The best parameter of the W_2^2 penalty barely moves.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
smoothing_parameters = [0; LogRange(1e-3, 1, 30)]
WPF_parameters = [0; 3 / dimensions * LogRange(1e-3, 1, 30); Inf]
W2_squared_parameters = [0; LogRange(3e-5, 3e-2, 30); Inf]
L1(ξ, ζ) = norm(ξ - ζ, 1)
L2(ξ, ζ) = norm(ξ - ζ, 2)

# Weights of each method for a demand history and one of its parameters.
methods = [("Smoothing", (demands, α) -> smoothing_weights(demands, α, 0), smoothing_parameters),
           ("WPF L1", (demands, λ) -> interior_point_WPF_weights(demands, λ, L1), WPF_parameters),
           ("W2² WPF L2", (demands, λ) -> W2_squared_WPF_weights(demands, λ, L2), W2_squared_parameters)]

# Indices of the smallest and largest positive finite value of each grid.
grid_edges(parameters) = [findfirst(p -> 0 < p < Inf, parameters), findlast(p -> 0 < p < Inf, parameters)]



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


# Demands and mode means of every repetition, as in ex-post-nonstationarity-newsvendor.jl. Mode i
# starts at i * (100, ..., 100). Each period draws its demand from a mode chosen uniformly at random
# and then shifts every mode by shift_size times a standard normal draw. Each repetition has its own
# random numbers so that its draws are the same at every shift size. Underage costs are drawn and
# discarded so that the draws match ex-post-nonstationarity-newsvendor.jl.
function simulate(modes, shift_size)

        demands = [Vector{Vector{Float64}}(undef, T) for _ in 1:repetitions]
        mode_means = [Vector{Vector{Vector{Float64}}}(undef, T + 1) for _ in 1:repetitions]

        Threads.@threads for repetition in 1:repetitions

                rng = Xoshiro(repetition)
                rand(rng, 3:9, dimensions)
                μs = [fill(100.0 * i, dimensions) for i in 1:modes]

                for t in 1:T
                        mode_means[repetition][t] = copy.(μs)
                        demands[repetition][t] = μs[rand(rng, 1:modes)] + σ * randn(rng, dimensions)
                        for i in eachindex(μs); μs[i] += shift_size * randn(rng, dimensions); end

                end
                mode_means[repetition][T + 1] = copy.(μs)

        end

        return demands, mode_means
end

# Expected cost of every parameter of a method in every repetition. The order uses demands 1 to T.
# Its expected cost averages over the shift from P_T to P_{T+1} and then over the demand of P_{T+1},
# so each mode is normal with the mean of period T and variance σ^2 + shift_size^2 in each dimension.
function expected_costs(solve_for_weights, parameters, demands, mode_means, underage_costs, overage_costs, shift_size)

        costs = zeros(repetitions, length(parameters))
        Threads.@threads for (k, repetition) in collect(IterTools.product(eachindex(parameters), 1:repetitions))
                weights = solve_for_weights(demands[repetition], parameters[k])
                order = newsvendor_order(demands[repetition], weights, underage_costs[repetition], overage_costs[repetition])
                costs[repetition, k] = expected_newsvendor_loss(order, mode_means[repetition][T], sqrt(σ^2 + shift_size^2), underage_costs[repetition], overage_costs[repetition])
        end

        return costs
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
underage_costs = [fill(underage_cost, dimensions) for _ in 1:repetitions]
overage_costs = [ones(dimensions) for _ in 1:repetitions]
results = []
for modes in Modes, shift_size in shift_sizes

        demands, mode_means = simulate(modes, shift_size)
        oracle = oracle_costs(mode_means, underage_costs, overage_costs)
        chosen = Dict()
        for (method, solve_for_weights, parameters) in methods
                costs = expected_costs(solve_for_weights, parameters, demands, mode_means, underage_costs, overage_costs, shift_size)
                best = argmin(vec(mean(costs, dims = 1)))
                chosen[method] = (costs[:, best], parameters[best], best)
        end

        smoothing = chosen["Smoothing"][1]
        println(@sprintf("%d modes, shift size %4.1f | oracle %.2f", modes, shift_size, mean(oracle)))
        for (method, (costs, parameter, index)) in [("Oracle", (oracle, NaN, 0)); [(method, chosen[method]) for (method, _, _) in methods]]
                excess = 100 * (costs - oracle) / mean(oracle)
                difference = 100 * (costs - smoothing) / mean(smoothing)
                push!(results, (modes = modes, shift_size = shift_size, method = method, cost = mean(costs), cost_sem = sem(costs), parameter = string(parameter),
                                excess = mean(excess), excess_sem = sem(excess), difference = mean(difference), difference_sem = sem(difference)))
                edge = method != "Oracle" && index in grid_edges(only(m[3] for m in methods if m[1] == method)) ? " (grid edge)" : ""
                if method != "Oracle"; println(@sprintf("        %-11s %5.1f%% of oracle, %+5.1f ± %.1f%% vs smoothing at %.3g%s", method, 100 * mean(oracle) / mean(costs), mean(difference), sem(difference), parameter, edge)); end

        end
        CSV.write("data/ex-post-squared-WPF-newsvendor-$(dimensions)-dimensions.csv", results)

end
