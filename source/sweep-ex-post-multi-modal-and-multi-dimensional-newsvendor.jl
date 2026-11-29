using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using IterTools, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")

# Ex-post costs of smoothing and of WPF with the L1, L2 and L∞ norms for every number of dimensions
# and modes, as in tabulate-ex-post-multi-modal-and-multi-dimensional-newsvendor.jl. Saves the
# results to data/ex-post-dimensions-modes-and-norms.csv.



# Constant costs keep newsvendor_loss fast over the 10,000 future samples.
const Cu = 4  # Underage cost.
const Co = 1  # Overage cost.

Dimensions = 1:10
Modes = 1:10
history_lengths = [100]
repetitions = 100

LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
smoothing_parameters = [0; LogRange(1e-4, 1, 30)]
WPF_parameters = [[0]; LogRange(1e-3, 1e0, 30); Inf]
norms = [("L1", (ξ, ζ) -> norm(ξ - ζ, 1)), ("L2", (ξ, ζ) -> norm(ξ - ζ, 2)), ("L∞", (ξ, ζ) -> norm(ξ - ζ, Inf))]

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



# Demand histories and 10,000 future demands of every repetition, generated exactly as in the
# Table 2 and Table 3 scripts.
function simulate(dimensions, modes, history_length)

        Random.seed!(42)

        # Initial demand-distribution parameters. Mixture of axis-aligned normals.
        μ = [i*100 for i in 1:modes]
        σ = 20

        # Demand-mode shift-distribution parameters.
        shift_distribution = [MvNormal(zeros(dimensions), (15^2) * I) for _ in 1:modes]

        demands = [[zeros(dimensions) for _ in 1:history_length] for _ in 1:repetitions]
        final_demand = [[Vector{Float64}(undef, dimensions) for _ in 1:10000] for _ in 1:repetitions]

        for repetition in 1:repetitions

                μs = [ones(dimensions) * μ[i] for i in 1:modes]

                for t in 1:history_length
                        demands[repetition][t] = rand(MixtureModel(MvNormal, [(μs[i], Diagonal(fill((σ)^2, dimensions))) for i in 1:modes]))
                        for i in eachindex(μs); μs[i] += rand(shift_distribution[1]); end

                end

                for j in 1:length(final_demand[1])
                        final_demand[repetition][j] =
                                rand(MixtureModel(MvNormal, [(μs[i] + rand(shift_distribution[i]), Diagonal(fill((σ)^2, dimensions))) for i in 1:modes]))

                end
        end

        return demands, final_demand
end

# Cost of each repetition for the parameter of smallest average cost over all repetitions (ex post),
# and that parameter.
function ex_post(solve_for_weights, parameters, distance_function, demands, final_demand)

        costs = zeros(repetitions, length(parameters))
        Threads.@threads for (k, repetition) in collect(IterTools.product(eachindex(parameters), 1:repetitions))
                order = newsvendor_order(demands[repetition], solve_for_weights(demands[repetition], parameters[k], distance_function))
                costs[repetition, k] = mean([newsvendor_loss(order, demand) for demand in final_demand[repetition]])
        end
        best = argmin(vec(mean(costs, dims = 1)))

        return costs[:, best], parameters[best]
end



# Loop through every history length, number of dimensions and number of modes, and save a row for
# smoothing and each WPF norm with its percentage difference from smoothing.
results = []
for history_length in history_lengths, dimensions in Dimensions, modes in Modes

        demands, final_demand = simulate(dimensions, modes, history_length)
        smoothing_costs, smoothing_parameter = ex_post(smoothing_weights, smoothing_parameters, 0, demands, final_demand)
        push!(results, (history_length = history_length, dimensions = dimensions, modes = modes, method = "Smoothing",
                        cost = mean(smoothing_costs), cost_sem = sem(smoothing_costs), parameter = smoothing_parameter,
                        difference = 0.0, difference_sem = 0.0))

        line = @sprintf("history %d, %2d dimensions, %2d modes | smoothing %.1f", history_length, dimensions, modes, mean(smoothing_costs))
        for (name, distance_function) in norms
                WPF_costs, WPF_parameter = ex_post(interior_point_WPF_weights, WPF_parameters, distance_function, demands, final_demand)
                difference = 100 * (WPF_costs - smoothing_costs) / mean(smoothing_costs)
                push!(results, (history_length = history_length, dimensions = dimensions, modes = modes, method = "WPF $name",
                                cost = mean(WPF_costs), cost_sem = sem(WPF_costs), parameter = WPF_parameter,
                                difference = mean(difference), difference_sem = sem(difference)))
                line *= @sprintf(" | WPF %s %+.1f ± %.1f%% at %.3g", name, mean(difference), sem(difference), WPF_parameter)

        end
        println(line)

end

CSV.write("data/ex-post-dimensions-modes-and-norms.csv", results)
