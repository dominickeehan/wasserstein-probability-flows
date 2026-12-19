using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using IterTools, Printf, CSV

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("squared-WPF-weights.jl")
include("time-varying-WPF-weights.jl")

# Ex-post costs of smoothing, WPF with the L1 norm and WPF with the W_2^2 penalty and the L2 norm,
# each with a constant penalty and with penalties λ[t] that follow the true speed of change, on the
# base process of sweep-ex-post-demand-processes-newsvendor.jl with a cyclic drift added. Saves the
# results to data/ex-post-cyclic-trend-newsvendor.csv.



# Constant costs keep the newsvendor loss fast over the 10,000 future samples.
const Cu = 4  # Underage cost.
const Co = 1  # Overage cost.

dimensions = 3
Modes = [1, 2, 3]
history_length = 100
repetitions = 300
number_of_future_samples = 10000
σ = 20  # Standard deviation of demand around each mode.
τ = 15  # Standard deviation of each random shift of each mode.

# Drift of every mode in every dimension from period t to t + 1, with a phase φ and a period P drawn
# for each history.
processes = [("Speeds up and slows", (t, φ, P) -> 5 * (1 + sin(2π * t / P + φ))),
             ("Rises and falls", (t, φ, P) -> 10 * sin(2π * t / P + φ))]

# Penalty λ[t] = scale * shape[t] with shape[t] the true expected shift of step t to the power -γ.
# The shift is E| v + τ Z | in each dimension for W_1 and E( v + τ Z )^2 for W_2^2, where v is the
# drift and Z a standard normal, as the scale of a Laplace prior is its mean absolute value and the
# variance of a normal prior is its mean square. Each shape has mean(1 ./ shape) = 1 so that the
# scale grids match the constant penalty, which γ = 0 gives.
exponents = [0, 1, 2, 4, 8, 16]
mean_absolute_shift(v) = τ * sqrt(2 / π) * exp(-v^2 / (2τ^2)) + v * (1 - 2 * cdf(Normal(), -v / τ))
mean_squared_shift(v) = v^2 + τ^2
function penalty_shape(drifts, squared, γ)

        shape = (squared ? mean_squared_shift.(drifts) : mean_absolute_shift.(drifts)) .^ -γ

        return shape * mean(1 ./ shape)
end

LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
smoothing_parameters = [0; LogRange(1e-4, 1, 30)]
WPF_parameters = [0; LogRange(1e-3, 1, 30); Inf]
W2_squared_parameters = [0; LogRange(3e-5, 3e-2, 30); Inf]
L1(ξ, ζ) = norm(ξ - ζ, 1)
L2(ξ, ζ) = norm(ξ - ζ, 2)

# Weights of each WPF for a history, a scale and the shape of its penalties.
WPF_methods = [("WPF L1", (demands, λ) -> time_varying_WPF_weights(demands, λ, L1), false, WPF_parameters),
               ("W2² WPF L2", (demands, λ) -> time_varying_WPF_weights(demands, λ, L2; squared = true), true, W2_squared_parameters)]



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


# Demand histories, the drifts of their steps and future demands of every repetition. Mode k starts
# at 100k in every dimension. Each period draws its demand from a mode chosen uniformly at random
# and then moves every mode by the drift plus τ times a standard normal draw. As in sweep-ex-post-demand-processes-newsvendor.jl,
# the future demands are of period history_length + 2, shifting the modes once more after the
# history for each future sample.
function simulate(drift, K)

        demands = [Vector{Vector{Float64}}(undef, history_length) for _ in 1:repetitions]
        drifts = [zeros(history_length - 1) for _ in 1:repetitions]
        future_demands = [zeros(dimensions, number_of_future_samples) for _ in 1:repetitions]

        Threads.@threads for repetition in 1:repetitions

                rng = Xoshiro(repetition)
                φ, P = 2π * rand(rng), 20 + 20 * rand(rng)
                means = [fill(100.0 * k, dimensions) for k in 1:K]

                for t in 1:history_length
                        demands[repetition][t] = means[rand(rng, 1:K)] + σ * randn(rng, dimensions)
                        means = [μ .+ drift(t, φ, P) + τ * randn(rng, dimensions) for μ in means]
                        if t < history_length; drifts[repetition][t] = drift(t, φ, P); end

                end

                for j in 1:number_of_future_samples
                        future_means = [μ .+ drift(history_length + 1, φ, P) + τ * randn(rng, dimensions) for μ in means]
                        future_demands[repetition][:, j] = future_means[rand(rng, 1:K)] + σ * randn(rng, dimensions)
                end
        end

        return demands, drifts, future_demands
end

# Cost of every repetition and parameter for weights that depend on the repetition.
function costs_of(solve_for_weights, parameters, demands, future_demands)

        costs = zeros(repetitions, length(parameters))
        Threads.@threads for (k, repetition) in collect(IterTools.product(eachindex(parameters), 1:repetitions))
                order = newsvendor_order(demands[repetition], solve_for_weights(repetition, parameters[k]))
                costs[repetition, k] = average_newsvendor_loss(order, future_demands[repetition])
        end

        return costs
end



# Loop through every process and number of modes, and save a row for the oracle, smoothing and each
# WPF with a constant penalty and with time-varying penalties, with its percentage difference from
# smoothing, after each setting. Each method uses the parameters of smallest average cost over all
# repetitions (ex post). The oracle orders the newsvendor order of the future demands themselves.
results = []
for (name, drift) in processes, modes in Modes

        demands, drifts, future_demands = simulate(drift, modes)
        oracle = [average_newsvendor_loss(newsvendor_order(collect(eachcol(future_demands[r])), ones(number_of_future_samples)), future_demands[r]) for r in 1:repetitions]
        smoothing_costs = costs_of((r, α) -> smoothing_weights(demands[r], α, 0), smoothing_parameters, demands, future_demands)
        smoothing = smoothing_costs[:, argmin(vec(mean(smoothing_costs, dims = 1)))]
        rows = [("Oracle", oracle, NaN, NaN), ("Smoothing", smoothing, smoothing_parameters[argmin(vec(mean(smoothing_costs, dims = 1)))], NaN)]

        for (method, solve_for_weights, squared, parameters) in WPF_methods

                # Costs of every scale for every exponent γ of the shape.
                costs = [costs_of((r, scale) -> solve_for_weights(demands[r], scale * penalty_shape(drifts[r], squared, γ)), parameters, demands, future_demands) for γ in exponents]
                curves = [vec(mean(c, dims = 1)) for c in costs]
                constant = argmin(curves[1])
                γ_index, scale_index = Tuple(argmin([curves[g][k] for g in eachindex(exponents), k in eachindex(parameters)]))
                push!(rows, ("$method constant", costs[1][:, constant], parameters[constant], 0))
                push!(rows, ("$method time-varying", costs[γ_index][:, scale_index], parameters[scale_index], exponents[γ_index]))

        end

        line = @sprintf("%-19s %d modes", name, modes)
        for (method, costs, parameter, γ) in rows
                difference = 100 * (costs - smoothing) / mean(smoothing)
                push!(results, (process = name, modes = modes, method = method, cost = mean(costs), cost_sem = sem(costs), parameter = parameter, exponent = γ,
                                difference = mean(difference), difference_sem = sem(difference)))
                if method != "Smoothing"; line *= @sprintf(" | %s %+.1f ± %.1f%%", method, mean(difference), sem(difference)); end
                if occursin("WPF", method); line *= @sprintf(" at %.3g, γ = %d", parameter, γ); end

        end

        # Time-varying against constant penalties of each WPF, paired by repetition, with chosen
        # scales at either end of their grid marked.
        for (method, _, _, parameters) in WPF_methods
                (_, constant, constant_scale, _), (_, time_varying, time_varying_scale, _) = filter(row -> startswith(row[1], method), rows)
                difference = 100 * (time_varying - constant) / mean(constant)
                edges = any(scale in [parameters[2], parameters[end - 1]] for scale in [constant_scale, time_varying_scale]) ? " (grid edge)" : ""
                line *= @sprintf(" | %s time-varying vs constant %+.1f ± %.1f%%%s", method, mean(difference), sem(difference), edges)
        end
        println(line)
        CSV.write("data/ex-post-cyclic-trend-newsvendor.csv", results)

end
