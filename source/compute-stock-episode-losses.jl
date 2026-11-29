using LinearAlgebra, Random, Statistics, Dates, Serialization, Printf

include("weights.jl")
include("interior-point-WPF-weights.jl")
ρ = 0.1  # 1 - risk aversion parameter.
α = 0.05 # CVaR tail probability.
include("risk-averse-portfolio-optimizations.jl")
include("stock-returns-at-frequencies.jl")

# Computes the loss of the portfolio of every WPF parameter in every period of many episodes for
# tune-and-test-stock-episodes.jl. An episode draws subset_size stocks from the pool and starts at the
# first period of a year with no observations. Each period adds its returns to the observations, which
# WPF and SAA (WPF with λ = Inf) weight to choose the portfolio held over the next period. Saves the
# losses of every completed block of periods to data/stock-episode-losses-$(subset_size)-stocks.jls
# and resumes from it. Run as julia source/compute-stock-episode-losses.jl 100 monthly weekly daily
# for subsets of 100 stocks at every frequency.



subset_size = parse(Int, ARGS[1])
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
L1(ξ, ζ) = norm(ξ - ζ, 1)

# For each frequency, the WPF parameters, the years in which episodes start, the subsets of stocks
# (subset r draws from Xoshiro(r)), the number of periods in a year, the fewest observations that
# choose a portfolio, the longest episode and the number of periods in each block of work. The finite
# parameters run from where WPF puts almost all weight on the last observation to where it weights
# every observation uniformly, over the numbers of observations of each frequency. They are set for
# 100 stocks and scale with 100 / subset_size because the L1 distances grow with the number of stocks.
scale = 100 / subset_size
all_settings = Dict("monthly" => (parameters = [0; scale * LogRange(0.05, 60, 16); Inf], years = 2014:2021, subsets = 1:20, periods_per_year = 12, minimum_warm_up = 6, longest_episode = 144, block = 12),
                    "weekly" => (parameters = [0; scale * LogRange(0.1, 600, 16); Inf], years = 2014:2023, subsets = 1:10, periods_per_year = 52, minimum_warm_up = 13, longest_episode = 416, block = 13),
                    "daily" => (parameters = [0; scale * LogRange(0.5, 2000, 16); Inf], years = 2014:2025, subsets = 1:4, periods_per_year = 250, minimum_warm_up = 21, longest_episode = 750, block = 25))
settings = Dict(frequency => all_settings[frequency] for frequency in ARGS[2:end])
path = "data/stock-episode-losses-$(subset_size)-stocks.jls"

subset_stocks = Dict(subset => sort(randperm(Xoshiro(subset), size(daily_returns, 2))[1:subset_size]) for subset in 1:maximum(maximum(s.subsets) for s in values(settings)))
first_period(frequency, year) = findfirst(>=(Date(year, 1, 1)), frequencies[frequency][1])
episode_length(frequency, year) = min(settings[frequency].longest_episode, length(frequencies[frequency][1]) - first_period(frequency, year) + 1)
portfolio_loss(x, ξ) = -dot(x, ξ)

# WPF weights from the interior-point method, or from Ipopt in the rare solves where it stops early.
function solve_WPF_weights(pool, λ, distances)

        try
                return interior_point_WPF_weights(pool, λ, L1; distances = distances)
        catch
                return Ipopt_WPF_weights(pool, λ, L1; distances = distances)
        end

end



# Blocks of periods of every episode, cheapest first, so that every episode has its losses up to the
# same number of observations before any has more.
tasks = [(frequency, year, subset, τ_first, min(τ_first + s.block - 1, episode_length(frequency, year)))
         for (frequency, s) in settings for year in s.years for subset in s.subsets
         for τ_first in (s.minimum_warm_up + 1):s.block:episode_length(frequency, year)]
sort!(tasks, by = task -> task[5])

# Losses of every episode so far, with a row for each period and a column for each parameter, and the
# blocks already computed.
losses = Dict((frequency, year, subset) => fill(NaN, episode_length(frequency, year), length(s.parameters))
              for (frequency, s) in settings for year in s.years for subset in s.subsets)
completed = Set{Tuple{String, Int, Int, Int}}()
if isfile(path); (; losses, completed) = deserialize(path); end
remaining_tasks = [task for task in tasks if !(task[1:4] in completed)]
println("$(length(remaining_tasks)) of $(length(tasks)) blocks to compute on $(Threads.nthreads()) threads.")

# Save every five minutes and once every block is done. Writes to a temporary file first so that
# stopping the script never leaves a broken file.
save_lock, saved = ReentrantLock(), time()
function save()

        serialize(path * ".tmp", (; settings, subset_stocks, tickers, frequencies, losses, completed))
        mv(path * ".tmp", path; force = true)
        @printf("%s %d of %d blocks done\n", Dates.format(now(), "HH:MM"), length(completed), length(tasks))

end

# Loop through every block and choose a portfolio for each period and parameter from the observations
# of the earlier periods of its episode. A failed block is reported and left for the next run.
Threads.@threads :greedy for (frequency, year, subset, τ_first, τ_last) in remaining_tasks

        try
                returns, parameters, s0 = frequencies[frequency][2], settings[frequency].parameters, first_period(frequency, year)
                observations = [returns[s0 + τ - 1, subset_stocks[subset]] for τ in 1:τ_last]
                all_distances = WPF_distance_matrix(observations[1:(τ_last - 1)], L1)

                block_losses = zeros(τ_last - τ_first + 1, length(parameters))
                for τ in τ_first:τ_last
                        pool, distances = observations[1:(τ - 1)], all_distances[1:(τ - 1), 1:(τ - 1)]
                        for k in eachindex(parameters)
                                x = solve_risk_averse_portfolio(pool, solve_WPF_weights(pool, parameters[k], distances))
                                block_losses[τ - τ_first + 1, k] = portfolio_loss(x, observations[τ])
                        end

                end

                lock(save_lock) do
                        losses[(frequency, year, subset)][τ_first:τ_last, :] .= block_losses
                        push!(completed, (frequency, year, subset, τ_first))
                        if time() - saved > 300; save(); global saved = time(); end
                end
        catch error
                println("Block $frequency $year subset $subset periods $τ_first to $τ_last failed: $error")
        end

end
save()
