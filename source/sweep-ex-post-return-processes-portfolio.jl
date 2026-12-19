using Random, Distributions, Statistics, StatsBase
using LinearAlgebra
using Printf, CSV, Serialization
using JuMP, Gurobi

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("return-processes.jl")
include("return-process-stages.jl")

# Ex-post costs of windowing, smoothing, WPF11 and WPF22 on the mean-CVaR portfolio problem
#       min ρ E[-x·r] + (1 - ρ) CVaR_α[-x·r] subject to x ≥ 0 and Σ_i x[i] = 1
# for the synthetic return processes of return-processes.jl. Saves the results of one stage of
# return-process-stages.jl to data/ex-post-return-processes-portfolio-$(stage).csv and the cost of
# every parameter in every repetition to temp/synthetic-returns/$(stage).jls. Run as
# julia -t 5 source/sweep-ex-post-return-processes-portfolio.jl gap-and-speed for that stage.



stage = ARGS[1]
repetitions = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 200

# Weight ρ on the mean and tail probability α of each problem. The first is the paper's. The tail
# stage sweeps α at ρ = 0.1 and ρ at α = 0.1 and 0.2.
problems = [(0.1, 0.05), (0.1, 0.1), (0.1, 0.2), (0.5, 0.05), (0.5, 0.2)]
if stage == "tail"; problems = [[(0.1, α) for α in [0.05, 0.02, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225, 0.25, 0.3, 0.4, 0.5]]; [(ρ, α) for α in [0.1, 0.2] for ρ in [0.0, 0.3, 0.5, 0.7, 0.9]]]; end

# Log-spaced parameter grids of 30 values. Both WPF distance matrices are divided by their median,
# so that one grid runs from all weight on the last few returns to nearly equal weights in every process.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
windowing_parameters(T) = unique(ceil.(Int, LogRange(1, T, 30)))
smoothing_parameters = [0; LogRange(1e-3, 1, 30)]
WPF11_parameters = [0; LogRange(0.5, 500, 30); Inf]
WPF22_parameters = [0; LogRange(1, 1e5, 30); Inf]
L1(ξ, ζ) = norm(ξ - ζ, 1)
L2(ξ, ζ) = norm(ξ - ζ, 2)



# Weights of every parameter of every method for a return history, as (method, parameter, weights).
# WPF11 has the W_1 penalty with L1 distances. WPF22 has the W_2^2 penalty with L2 distances, whose
# cost of moving mass from return i to a later return j is d(i, j)^2 / (j - i) (see squared-WPF-weights.jl).
function candidate_weights(returns)

        T = length(returns)
        D1 = WPF_distance_matrix(returns, L1)
        D1 /= median(D1[i, j] for j in 2:T for i in 1:(j - 1))
        D2 = WPF_distance_matrix(returns, L2)
        D2 /= median(D2[i, j] for j in 2:T for i in 1:(j - 1))
        W2_squared_costs = [i == j ? 0.0 : D2[i, j]^2 / abs(j - i) for i in 1:T, j in 1:T]

        candidates = Any[("SAA", NaN, fill(1 / T, T))]
        for s in windowing_parameters(T); push!(candidates, ("Windowing", s, windowing_weights(returns, s, 0))); end
        for α in smoothing_parameters; push!(candidates, ("Smoothing", α, smoothing_weights(returns, α, 0))); end
        for λ in WPF11_parameters; push!(candidates, ("WPF11", λ, interior_point_WPF_weights(returns, λ, L1; distances = D1))); end
        for λ in WPF22_parameters; push!(candidates, ("WPF22", λ, interior_point_WPF_weights(returns, λ, L2; distances = W2_squared_costs))); end

        return candidates
end


# Linear program of the portfolio problem for the scenarios in the rows of R, with CVaR threshold τ
# and excess losses z. Its objective is set by solve_portfolio!. Each model gets its own Gurobi
# environment, started without the licence banner, as environments are not thread safe.
const model_lock = ReentrantLock()
function portfolio_model(R)

        N, m = size(R)
        model = lock(model_lock) do; direct_model(optimizer_with_attributes(() -> Gurobi.Optimizer(Gurobi.Env(Dict{String, Any}("OutputFlag" => 0))), "Threads" => 1)); end
        @variable(model, x[1:m] >= 0)
        @variable(model, τ)
        @variable(model, z[1:N] >= 0)
        @constraint(model, sum(x) == 1)
        @constraint(model, z .+ R * x .+ τ .>= 0)
        @objective(model, Min, τ)

        return model, x, τ, z
end

# Portfolio minimizing
#       - ρ Σ_i weights[i] * R[i, :]·x + (1 - ρ) * (τ + Σ_i weights[i] * z[i] / α)
# for the weighted scenarios.
function solve_portfolio!(model, x, τ, z, R, weights, ρ, α)

        mean_return = R' * weights
        for i in eachindex(x); set_objective_coefficient(model, x[i], -ρ * mean_return[i]); end
        set_objective_coefficient(model, τ, 1 - ρ)
        for i in eachindex(z); set_objective_coefficient(model, z[i], (1 - ρ) / α * weights[i]); end
        optimize!(model)

        return value.(x)
end


# Mean and standard deviation of the loss -x·r of a portfolio in each component of the mixture
# returned by simulate_returns.
function loss_components(x, mixture)

        spread = sqrt(sum(abs2, mixture.σ .* x) + dot(mixture.loadings, x)^2)

        return -(mixture.means * x), max.(mixture.scales * spread, 1e-12)
end

# Threshold τ with probability α of a larger loss, found by bisection, for a loss that is a mixture
# of normals.
function value_at_risk(probabilities, means, sds, α)

        lower, upper = minimum(means - 10 * sds), maximum(means + 10 * sds)
        for _ in 1:60
                middle = (lower + upper) / 2
                if sum(probabilities[c] * ccdf(Normal(means[c], sds[c]), middle) for c in eachindex(means)) > α; lower = middle; else upper = middle; end
        end

        return (lower + upper) / 2
end

# CVaR_α of a loss that is a mixture of normals. For one normal with mean μ and standard deviation
# s and z = (τ - μ) / s the expected excess over τ is
#       (μ - τ) * (1 - Φ(z)) + s * φ(z).
function conditional_value_at_risk(probabilities, means, sds, α)

        τ = value_at_risk(probabilities, means, sds, α)
        excess = sum(probabilities[c] * ((means[c] - τ) * ccdf(Normal(means[c], sds[c]), τ) + sds[c]^2 * pdf(Normal(means[c], sds[c]), τ)) for c in eachindex(means))

        return τ + excess / α
end

# Cost ρ E[-x·r] + (1 - ρ) CVaR_α[-x·r] of a portfolio under a mixture.
function portfolio_cost(x, mixture, ρ, α)

        means, sds = loss_components(x, mixture)

        return ρ * dot(mixture.probabilities, means) + (1 - ρ) * conditional_value_at_risk(mixture.probabilities, means, sds, α)
end

# Gradient of portfolio_cost in x. The CVaR term has gradient E[-r | -x·r ≥ τ] at the threshold τ.
function portfolio_cost_gradient(x, mixture, ρ, α)

        means, sds = loss_components(x, mixture)
        τ = value_at_risk(mixture.probabilities, means, sds, α)
        spread = sqrt(sum(abs2, mixture.σ .* x) + dot(mixture.loadings, x)^2)
        spread_gradient = (mixture.σ .^ 2 .* x + mixture.loadings * dot(mixture.loadings, x)) / max(spread, 1e-12)
        gradient = zeros(length(x))
        for c in eachindex(means)
                tail, density = ccdf(Normal(means[c], sds[c]), τ), sds[c] * pdf(Normal(means[c], sds[c]), τ)
                gradient -= mixture.probabilities[c] * (ρ + (1 - ρ) * tail / α) * mixture.means[c, :]
                gradient += mixture.probabilities[c] * (1 - ρ) * density / α * mixture.scales[c] * spread_gradient

        end

        return gradient
end

# Closest point of the simplex to v.
function project_simplex(v)

        sorted = sort(v; rev = true)
        cumulative, θ = 0.0, 0.0
        for i in eachindex(sorted)
                cumulative += sorted[i]
                if sorted[i] - (cumulative - 1) / i > 0; θ = (cumulative - 1) / i; end
        end

        return max.(v .- θ, 0.0)
end

# Portfolio of smallest cost under a mixture, by projected gradient steps that halve until the cost
# falls enough. The cost is convex in the portfolio.
function oracle_portfolio(mixture, ρ, α)

        x = fill(1 / length(mixture.σ), length(mixture.σ))
        cost, step = portfolio_cost(x, mixture, ρ, α), 1.0
        for _ in 1:5000
                gradient = portfolio_cost_gradient(x, mixture, ρ, α)
                new_x, new_cost = x, cost
                for _ in 1:60
                        new_x = project_simplex(x - step * gradient)
                        new_cost = portfolio_cost(new_x, mixture, ρ, α)
                        if new_cost <= cost + dot(gradient, new_x - x) + sum(abs2, new_x - x) / (2 * step); break; end
                        step /= 2
                end
                moved = norm(new_x - x, 1)
                x, cost, step = new_x, new_cost, 2 * step
                if moved < 1e-9; break; end

        end

        return x
end



# Costs of one repetition, parameters × problems, for the portfolio of every parameter of every
# method under the distribution of the next period's returns. Also the costs of an oracle that knows
# this distribution and the means and standard deviations of each portfolio's loss in each of its components.
function repetition_costs(process, repetition)

        returns, mixture = simulate_returns(Xoshiro(repetition), process)
        candidates = candidate_weights(returns)
        R = reduce(vcat, transpose.(returns))
        model, x, τ, z = portfolio_model(R)

        costs = zeros(length(candidates), length(problems))
        loss_means = zeros(length(candidates), length(problems), length(mixture.probabilities))
        loss_sds = zeros(length(candidates), length(problems), length(mixture.probabilities))
        for (j, (ρ, α)) in enumerate(problems), (i, (_, _, weights)) in enumerate(candidates)
                portfolio = solve_portfolio!(model, x, τ, z, R, weights, ρ, α)
                costs[i, j] = portfolio_cost(portfolio, mixture, ρ, α)
                loss_means[i, j, :], loss_sds[i, j, :] = loss_components(portfolio, mixture)
        end
        oracle_portfolios = [oracle_portfolio(mixture, ρ, α) for (ρ, α) in problems]
        oracle = [portfolio_cost(oracle_portfolios[j], mixture, ρ, α) for (j, (ρ, α)) in enumerate(problems)]

        return (costs = costs, oracle = oracle, loss_means = loss_means, loss_sds = loss_sds, probabilities = mixture.probabilities,
                oracle_loss = loss_components(oracle_portfolios[1], mixture), labels = [(method, parameter) for (method, parameter, _) in candidates])
end

# Cost of losses pooled over the repetitions, as the paper's cost of a method on real returns pools
# the losses of every test period. The pooled losses are a mixture of every repetition's components,
# with the given means and standard deviations for each repetition.
function pooled_cost(runs, means, sds, ρ, α)

        probabilities = reduce(vcat, [run.probabilities for run in runs]) / length(runs)

        return ρ * dot(probabilities, reduce(vcat, means)) + (1 - ρ) * conditional_value_at_risk(probabilities, reduce(vcat, means), reduce(vcat, sds), α)
end



# Loop through every process of the stage and save a row for the oracle and each method on each
# problem after each process. Each method uses the parameter of smallest average cost over all
# repetitions (ex post). The score is the cost with SAA at 100. Regret is the cost above the
# oracle's with SAA at 100, and its standard error is that of the difference from SAA paired by
# repetition. The lead is the regret of the better of windowing and smoothing minus the method's
# regret, with the standard error of that difference paired by repetition. The cross-fitted regret
# chooses the parameter on the odd repetitions for the even ones and the other way round. The pooled
# regret is for the paper's problem only, with the cost of the pooled losses and the parameter best
# for it.
mkpath("temp/synthetic-returns")
methods = ["SAA", "Windowing", "Smoothing", "WPF11", "WPF22"]
results, saved_costs = [], Dict()
for (name, level, process) in stages[stage]

        seconds = @elapsed begin
                runs = Vector{Any}(undef, repetitions)
                Threads.@threads :greedy for repetition in 1:repetitions; runs[repetition] = repetition_costs(process, repetition); end
        end
        labels = runs[1].labels
        costs = cat([run.costs for run in runs]...; dims = 3)
        oracle = reduce(hcat, [run.oracle for run in runs])
        saved_costs[(name, level)] = (costs = costs, oracle = oracle, labels = labels, problems = problems)
        odd, even = 1:2:repetitions, 2:2:repetitions
        pooled(i, ρ, α) = pooled_cost(runs, [run.loss_means[i, 1, :] for run in runs], [run.loss_sds[i, 1, :] for run in runs], ρ, α)

        for (j, (ρ, α)) in enumerate(problems)

                rows = Dict(method => findall(label -> label[1] == method, labels) for method in methods)
                best = Dict(method => rows[method][argmin([mean(costs[i, j, :]) for i in rows[method]])] for method in methods)
                SAA = costs[1, j, :]
                SAA_regret = mean(SAA) - mean(oracle[j, :])
                baseline = costs[mean(costs[best["Windowing"], j, :]) < mean(costs[best["Smoothing"], j, :]) ? best["Windowing"] : best["Smoothing"], j, :]
                SAA_pooled = j == 1 ? pooled(1, ρ, α) : NaN
                oracle_pooled = j == 1 ? pooled_cost(runs, [run.oracle_loss[1] for run in runs], [run.oracle_loss[2] for run in runs], ρ, α) : NaN
                line = @sprintf("%-26s %-26s ρ %.1f α %.3g | cost SAA %6.3f oracle %6.3f | regret", name, level, ρ, α, mean(SAA), mean(oracle[j, :]))
                push!(results, (stage = stage, process = name, level = level, assets = process.assets, T = process.T, ρ = ρ, α = α, method = "Oracle", parameter = NaN,
                                cost = mean(oracle[j, :]), cost_sem = sem(oracle[j, :]), score = 100 * mean(oracle[j, :]) / mean(SAA), regret = 0.0, regret_sem = 100 * sem(oracle[j, :] - SAA) / SAA_regret,
                                lead = 100 * mean(baseline - oracle[j, :]) / SAA_regret, lead_sem = 100 * sem(baseline - oracle[j, :]) / SAA_regret,
                                cross_fitted_regret = 0.0, pooled_regret = 0.0, grid_edge = false))

                for method in methods

                        method_costs = costs[best[method], j, :]
                        best_for_odd = rows[method][argmin([mean(costs[i, j, odd]) for i in rows[method]])]
                        best_for_even = rows[method][argmin([mean(costs[i, j, even]) for i in rows[method]])]
                        cross_fitted = (sum(costs[best_for_odd, j, even]) + sum(costs[best_for_even, j, odd])) / repetitions
                        best_pooled = j == 1 ? minimum(pooled(i, ρ, α) for i in rows[method]) : NaN
                        positive = [i for i in rows[method] if 0 < labels[i][2] < Inf]
                        edge = method in ["Smoothing", "WPF11", "WPF22"] && (best[method] == first(positive) || best[method] == last(positive))

                        push!(results, (stage = stage, process = name, level = level, assets = process.assets, T = process.T, ρ = ρ, α = α, method = method, parameter = float(labels[best[method]][2]),
                                        cost = mean(method_costs), cost_sem = sem(method_costs), score = 100 * mean(method_costs) / mean(SAA),
                                        regret = 100 * (mean(method_costs) - mean(oracle[j, :])) / SAA_regret, regret_sem = 100 * sem(method_costs - SAA) / SAA_regret,
                                        lead = 100 * mean(baseline - method_costs) / SAA_regret, lead_sem = 100 * sem(baseline - method_costs) / SAA_regret,
                                        cross_fitted_regret = 100 * (cross_fitted - mean(oracle[j, :])) / SAA_regret, pooled_regret = 100 * (best_pooled - oracle_pooled) / (SAA_pooled - oracle_pooled), grid_edge = edge))
                        if method != "SAA"; line *= @sprintf(" | %s %5.1f%s", method, results[end].regret, edge ? " (edge)" : ""); end
                        if startswith(method, "WPF"); line *= @sprintf(" lead %+5.1f ± %.1f", results[end].lead, results[end].lead_sem); end

                end
                println(line)

        end
        @printf("        %.0f seconds\n", seconds); flush(stdout)
        CSV.write("data/ex-post-return-processes-portfolio-$(stage).csv", results)
        serialize("temp/synthetic-returns/$(stage).jls", saved_costs)

end
