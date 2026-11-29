using LinearAlgebra, Random, Statistics, StatsBase
using Dates, CSV, Printf, ProgressBars, Serialization

include("weights.jl")
include("interior-point-WPF-weights.jl")
ρ = 0.1  # 1 - risk aversion parameter.
α = 0.05 # CVaR tail probability.
include("risk-averse-portfolio-optimizations.jl")

# Trains and tests WPF with the L1 norm against SAA on random subsets of the daily stock returns from
# download-daily-stock-returns-S&P-500.jl, as train-and-test-stock-returns.jl does on ten stocks with
# monthly returns. Saves the daily loss of every candidate parameter to
# data/train-and-test-daily-stock-returns-losses.jls and the results of every subset to
# data/train-and-test-daily-stock-returns.csv.



# Random subsets of subset_size stocks from the pool. Subset r draws from Xoshiro(r).
subset_size = 100
subsets = 1:20

# Each portfolio is chosen from the returns of the previous estimation_window trading days (two years)
# and held for the next rebalancing_period trading days (about a month). Testing starts on the first
# trading day of first_testing_date. Each testing portfolio uses the parameter of smallest risk-adjusted
# cost over the daily losses of the previous parameter tuning window (one or two years).
estimation_window = 504
rebalancing_period = 21
first_testing_date = Date(2019, 1, 1)
parameter_tuning_windows = [252, 504]

# SAA is WPF with λ = Inf, which weights the estimation window uniformly. On these returns λ = 1 puts
# almost all weight on the last few days and WPF weights are uniform from about λ = 800, so the finite
# parameters stop at 500.
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
L1(ξ, ζ) = norm(ξ - ζ, 1)
WPF_parameters = [0; LogRange(1, 500, 16); Inf]



# Daily returns of every stock in the pool, with a row for each trading day.
data = CSV.File("data/daily-stock-returns-S&P-500-2014-survivors.csv")
dates = Date.(data.Date)
tickers = propertynames(data)[2:end]
returns = reduce(hcat, [collect(Float64, getproperty(data, ticker)) for ticker in tickers])
number_of_days, number_of_stocks = size(returns)

subset_stocks = [sort(randperm(Xoshiro(subset), number_of_stocks)[1:subset_size]) for subset in subsets]

# Days on which a new portfolio is chosen. They go back far enough before testing to give every
# testing portfolio a full tuning window of losses.
testing_start = findfirst(>=(first_testing_date), dates)
first_stage = testing_start - rebalancing_period * cld(maximum(parameter_tuning_windows), rebalancing_period)
stages = first_stage:rebalancing_period:number_of_days
testing_stages = [stage for stage in stages if stage >= testing_start]
held_days(stage) = stage:min(stage + rebalancing_period - 1, number_of_days)

portfolio_loss(x, ξ) = -dot(x, ξ)
risk_adjusted_cost(costs) = ρ * mean(costs) + (1 - ρ) * unweighted_cvar(costs)



# Daily loss of the portfolio of every WPF parameter on each day from the first stage on, for every
# subset. Each stage and subset solves for the weights of all parameters on the same distances.
losses = [fill(NaN, number_of_days, length(WPF_parameters)) for _ in subsets]
Threads.@threads :greedy for (stage, subset_index) in ProgressBar(collect(Iterators.product(stages, eachindex(subsets))))

        stocks = subset_stocks[subset_index]
        samples = [returns[day, stocks] for day in (stage - estimation_window):(stage - 1)]
        distances = WPF_distance_matrix(samples, L1)

        for k in eachindex(WPF_parameters)
                x = solve_risk_averse_portfolio(samples, interior_point_WPF_weights(samples, WPF_parameters[k], L1; distances = distances))
                for day in held_days(stage); losses[subset_index][day, k] = portfolio_loss(x, returns[day, stocks]); end
        end

end
serialize("data/train-and-test-daily-stock-returns-losses.jls", (; subsets, subset_size, WPF_parameters, dates, stages, losses))



# Testing losses of each subset with the parameter of smallest risk-adjusted cost over each tuning
# window, and the parameters chosen. The ex post losses use the single parameter of smallest average
# testing cost over all subsets, chosen in hindsight.
testing_days = testing_start:number_of_days
tuned = Dict()
for window in parameter_tuning_windows
        tuned[window] = map(eachindex(subsets)) do subset_index
                testing_losses, chosen_parameters = Float64[], Float64[]
                for stage in testing_stages
                        k = argmin([risk_adjusted_cost(losses[subset_index][(stage - window):(stage - 1), k]) for k in eachindex(WPF_parameters)])
                        append!(testing_losses, losses[subset_index][held_days(stage), k])
                        push!(chosen_parameters, WPF_parameters[k])
                end

                return testing_losses, chosen_parameters
        end

end
ex_post_index = argmin([mean(risk_adjusted_cost(losses[subset_index][testing_days, k]) for subset_index in eachindex(subsets)) for k in eachindex(WPF_parameters)])
tuned["ex post"] = [(losses[subset_index][testing_days, ex_post_index], fill(WPF_parameters[ex_post_index], length(testing_stages))) for subset_index in eachindex(subsets)]

# Save a row for each tuning window and subset with the costs of WPF and SAA, and print the
# percentage differences from SAA over all subsets.
results = []
for window in [parameter_tuning_windows; "ex post"]

        differences = Float64[]
        for subset_index in eachindex(subsets)
                WPF_losses, chosen_parameters = tuned[window][subset_index]
                SAA_losses = losses[subset_index][testing_days, end]
                WPF_cost, SAA_cost = risk_adjusted_cost(WPF_losses), risk_adjusted_cost(SAA_losses)
                push!(differences, 100 * (WPF_cost - SAA_cost) / SAA_cost)
                push!(results, (window = string(window), subset = subsets[subset_index], WPF_cost = WPF_cost, SAA_cost = SAA_cost, difference = differences[end],
                                WPF_mean_loss = mean(WPF_losses), SAA_mean_loss = mean(SAA_losses), WPF_CVaR = unweighted_cvar(WPF_losses), SAA_CVaR = unweighted_cvar(SAA_losses),
                                WPF_wealth = prod(1 .- WPF_losses), SAA_wealth = prod(1 .- SAA_losses),
                                SAA_share = mean(chosen_parameters .== Inf), median_parameter = median(chosen_parameters)))
        end
        @printf("%-7s | WPF better on %d of %d subsets | difference from SAA %+.2f ± %.2f%% (median %+.2f%%)\n",
                window, count(<(0), differences), length(differences), mean(differences), sem(differences), median(differences))

end
CSV.write("data/train-and-test-daily-stock-returns.csv", results)
