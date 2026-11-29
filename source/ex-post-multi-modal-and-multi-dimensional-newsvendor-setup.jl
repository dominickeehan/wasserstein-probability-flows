using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using IterTools, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("w2-dro-newsvendor.jl")

# Functions shared by ex-post-nonstationarity-newsvendor.jl and
# tabulate-ex-post-dimensions-and-modes-newsvendor.jl, which repeat the experiments of the Table 2
# and Table 3 scripts with mode shifts of any size.



# Constant costs keep newsvendor_loss fast over the 10,000 future samples.
const Cu = 4  # Underage cost.
const Co = 1  # Overage cost.

repetitions = 1000
history_length = 100
number_of_future_samples = 10000

# Parameter grids of the Table 2 script, except for WPF, which uses the grid of the Table 3 script.
# DLBA pairs every ρ╱ε with every ambiguity radius.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
windowing_parameters = unique(ceil.(Int, LogRange(1, history_length, 30)))
smoothing_parameters = [0; LogRange(1e-4, 1, 30)]
WPF_parameters = [0; LinRange(1e-3, 1e-2, 10); LinRange(2e-2, 1e-1, 9); LinRange(2e-1, 1e0, 9); Inf]
DLBA_weight_parameters = [0; LogRange(1e-4, 1, 30)]
DLBA_radius_parameters = unique(round.([0.0; [radius for i in 0:2 for radius in LinRange(10.0^i, 10.0^(i + 1), 10)]], digits = 10))
DLBA_parameters = [(ρ╱ε, radius) for ρ╱ε in DLBA_weight_parameters for radius in DLBA_radius_parameters]
L1(ξ, ζ) = norm(ξ - ζ, 1)

# DLBA weights depend only on the history length and ρ╱ε, so they are solved once.
DLBA_weights = Dict(ρ╱ε => DLBA_W2_DRO_weights(1:history_length, ρ╱ε, 0) for ρ╱ε in DLBA_weight_parameters)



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

# Orders of each method for a demand history and one of its parameters.
SAA_order(demands, _) = newsvendor_order(demands, windowing_weights(demands, history_length, 0))
windowing_order(demands, s) = newsvendor_order(demands, windowing_weights(demands, s, 0))
smoothing_order(demands, α) = newsvendor_order(demands, smoothing_weights(demands, α, 0))
WPF_order(demands, λ) = newsvendor_order(demands, interior_point_WPF_weights(demands, λ, L1))
DLBA_order(demands, (ρ╱ε, radius)) = W2_DRO_newsvendor_order(demands, DLBA_weights[ρ╱ε], radius; underage_cost = Cu, overage_cost = Co)


# Demand histories and future demands of every repetition, generated as in the Table 2 and Table 3
# scripts but with mode shifts of standard deviation shift_size. The mixture is stationary at a
# shift size of 0 and as in those scripts at 15. Each shift is shift_size times a standard normal
# draw, which gives the same draws as the MvNormal shifts of those scripts and also works at 0.
function simulate(dimensions, modes, shift_size)

        Random.seed!(42)

        # Initial demand-distribution parameters. Mixture of axis-aligned normals.
        μ = [i*100 for i in 1:modes]
        σ = 20

        demands = [[zeros(dimensions) for _ in 1:history_length] for _ in 1:repetitions]
        future_demands = [[Vector{Float64}(undef, dimensions) for _ in 1:number_of_future_samples] for _ in 1:repetitions]

        for repetition in 1:repetitions

                μs = [ones(dimensions) * μ[i] for i in 1:modes]

                for t in 1:history_length
                        demands[repetition][t] = rand(MixtureModel(MvNormal, [(μs[i], Diagonal(fill((σ)^2, dimensions))) for i in 1:modes]))
                        for i in eachindex(μs); μs[i] += shift_size * randn(dimensions); end

                end

                # Each future demand shifts the modes once more, as in the Table 2 and Table 3 scripts.
                for j in 1:number_of_future_samples
                        future_demands[repetition][j] = rand(MixtureModel(MvNormal, [(μs[i] + shift_size * randn(dimensions), Diagonal(fill((σ)^2, dimensions))) for i in 1:modes]))
                end
        end

        return demands, future_demands
end

# Cost of each repetition for the parameter of smallest average cost over all repetitions (ex post),
# and that parameter.
function ex_post(solve_for_order, parameters, demands, future_demands)

        costs = zeros(repetitions, length(parameters))
        Threads.@threads for (k, repetition) in collect(IterTools.product(eachindex(parameters), 1:repetitions))
                order = solve_for_order(demands[repetition], parameters[k])
                costs[repetition, k] = mean(newsvendor_loss(order, future_demand) for future_demand in future_demands[repetition])
        end
        best = argmin(vec(mean(costs, dims = 1)))

        return costs[:, best], parameters[best]
end

# Cost of each repetition for an oracle that knows the distribution of the future demands and orders
# its newsvendor order.
function oracle_costs(future_demands)

        costs = zeros(repetitions)
        Threads.@threads for repetition in 1:repetitions
                order = newsvendor_order(future_demands[repetition], ones(number_of_future_samples))
                costs[repetition] = mean(newsvendor_loss(order, future_demand) for future_demand in future_demands[repetition])
        end

        return costs
end
