using Statistics, StatsBase, Serialization, Dates, Printf, CSV

ρ = 0.1  # 1 - risk aversion parameter.
α = 0.05 # CVaR tail probability.
include("risk-averse-portfolio-optimizations.jl")

# Tunes and tests WPF against SAA on the episodes of compute-stock-episode-losses.jl for every design
# below. Saves a row for each design and episode to data/tune-and-test-stock-episodes-$(subset_size)-stocks.csv
# and prints the designs with the largest average improvement over SAA, checked on episodes not used to
# pick them. Run as julia source/tune-and-test-stock-episodes.jl 100 for subsets of 100 stocks.



# An episode of a design runs for its horizon (in years). Its first warm_up periods only add
# observations. Its next tuning_window periods only record the losses of every parameter, and every
# later period is a testing period. A testing period uses the parameter of smallest risk-adjusted cost
# over the losses of the previous tuning_window periods (rolling) or of every period since the warm up
# (expanding), unless that cost is not smaller than the cost of SAA by the margin, when it uses SAA.
# The grid uses all 16 finite parameters, or every other one, with 0 and Inf. Designs with fewer
# testing periods than minimum_testing or a quarter of the horizon are skipped.
designs = Dict("monthly" => (horizons = [4, 6, 8, 10], warm_ups = [6, 12, 24, 36], tuning_windows = [6, 12, 24, 36], minimum_testing = 12),
               "weekly" => (horizons = [2, 3, 4, 6, 8], warm_ups = [13, 26, 52, 104], tuning_windows = [13, 26, 52, 104, 208], minimum_testing = 13),
               "daily" => (horizons = [1, 2, 3], warm_ups = [21, 63, 125, 250], tuning_windows = [21, 63, 125, 250, 500], minimum_testing = 63))
rules = ["rolling", "expanding"]
grids = Dict("16" => [1; 2:17; 18], "8" => [1; 2:2:17; 18])
margins = [0, 0.05, 0.1]

subset_size = parse(Int, ARGS[1])
(; settings, losses) = deserialize("data/stock-episode-losses-$(subset_size)-stocks.jls")
risk_adjusted_cost(costs) = ρ * mean(costs) + (1 - ρ) * unweighted_cvar(costs)



# Loop through every frequency and every episode whose losses are complete over each horizon, and
# record the testing cost of WPF and SAA for every design that fits in the horizon.
results, fixed_differences = [], Dict()
results_lock = ReentrantLock()
for frequency in keys(settings)

        s, design = settings[frequency], designs[frequency]
        SAA_index = length(s.parameters)
        episodes = sort([key for key in keys(losses) if key[1] == frequency])

        Threads.@threads for (_, year, subset) in episodes

                L = losses[(frequency, year, subset)]
                computed = findlast(τ -> all(!isnan, L[τ, :]), 1:size(L, 1))
                isnothing(computed) && continue
                computed = all(!isnan, L[(s.minimum_warm_up + 1):computed, :]) ? computed : 0

                for horizon in design.horizons, warm_up in design.warm_ups, tuning_window in design.tuning_windows, rule in rules

                        last_period = horizon * s.periods_per_year
                        testing_periods = (warm_up + tuning_window + 1):last_period
                        if last_period > computed || length(testing_periods) < max(design.minimum_testing, last_period / 4); continue; end

                        # Risk-adjusted cost of every parameter over the tuning losses of each testing period.
                        tuning_rows(τ) = rule == "rolling" ? ((τ - tuning_window):(τ - 1)) : ((warm_up + 1):(τ - 1))
                        tuning_costs = [risk_adjusted_cost(@view L[tuning_rows(τ), k]) for τ in testing_periods, k in 1:SAA_index]
                        SAA_losses = L[testing_periods, SAA_index]
                        SAA_cost = risk_adjusted_cost(SAA_losses)

                        # Testing cost of each single parameter relative to SAA, to see in hindsight whether any parameter beats SAA.
                        lock(results_lock) do
                                fixed_differences[(frequency, horizon, warm_up, tuning_window, year, subset)] =
                                        [100 * (risk_adjusted_cost(L[testing_periods, k]) - SAA_cost) / SAA_cost for k in 1:SAA_index]
                        end

                        # The SAA share counts the testing periods whose chosen portfolio has the loss of SAA, which includes
                        # finite parameters large enough to weight every observation uniformly.
                        for (grid, indices) in grids, margin in margins
                                best_index(τ_index) = indices[argmin(tuning_costs[τ_index, indices])]
                                chosen = [tuning_costs[τ_index, best_index(τ_index)] < tuning_costs[τ_index, SAA_index] - margin * abs(tuning_costs[τ_index, SAA_index]) ? best_index(τ_index) : SAA_index
                                          for τ_index in eachindex(testing_periods)]
                                WPF_losses = [L[testing_periods[τ_index], chosen[τ_index]] for τ_index in eachindex(testing_periods)]
                                WPF_cost = risk_adjusted_cost(WPF_losses)
                                lock(results_lock) do
                                        push!(results, (frequency = frequency, horizon = horizon, warm_up = warm_up, tuning_window = tuning_window, rule = rule, grid = grid, margin = margin,
                                                        year = year, subset = subset, testing_periods = length(testing_periods),
                                                        WPF_cost = WPF_cost, SAA_cost = SAA_cost, difference = 100 * (WPF_cost - SAA_cost) / SAA_cost,
                                                        SAA_share = mean(abs.(WPF_losses - SAA_losses) .< 1e-9), median_parameter = median(s.parameters[chosen])))
                                end
                        end

                end

        end

end
sort!(results, by = row -> (row.frequency, row.horizon, row.warm_up, row.tuning_window, row.rule, row.grid, row.margin, row.year, row.subset))
CSV.write("data/tune-and-test-stock-episodes-$(subset_size)-stocks.csv", results)



# Average result of each design over the episodes kept by keep.
function summarize(keep)

        groups = Dict()
        for row in results; if keep(row); push!(get!(groups, (row.frequency, row.horizon, row.warm_up, row.tuning_window, row.rule, row.grid, row.margin), []), row); end; end

        # Average difference of each single parameter from SAA over the same episodes and the best of them,
        # and the average difference of the best single parameter of each episode. Both are chosen in hindsight
        # and bound what tuning can achieve.
        fixed(row) = fixed_differences[(row.frequency, row.horizon, row.warm_up, row.tuning_window, row.year, row.subset)]
        best_fixed(rows) = minimum(mean(fixed(row)[k] for row in rows) for k in eachindex(settings[rows[1].frequency].parameters))
        best_fixed_by_episode(rows) = mean(minimum(fixed(row)) for row in rows)

        return Dict(design => (episodes = length(rows), difference = mean(row.difference for row in rows), difference_sem = sem([row.difference for row in rows]),
                               pooled_difference = 100 * (mean(row.WPF_cost for row in rows) - mean(row.SAA_cost for row in rows)) / mean(row.SAA_cost for row in rows),
                               wins = count(row.difference < 0 for row in rows), SAA_share = mean(row.SAA_share for row in rows), best_fixed = best_fixed(rows),
                               best_fixed_by_episode = best_fixed_by_episode(rows))
                    for (design, rows) in groups)
end

format_design(design) = @sprintf("%-7s %2dy warm up %3d tuning %3d %-9s grid %2s margin %2.0f%%", design[1:6]..., 100 * design[7])
format_summary(summary) = @sprintf("%+6.2f ± %.2f%% (pooled %+6.2f%%), WPF better in %3d of %3d, SAA chosen %3.0f%%, best λ in hindsight %+.2f%% (each episode %+.2f%%)",
                                   summary.difference, summary.difference_sem, summary.pooled_difference, summary.wins, summary.episodes, 100 * summary.SAA_share,
                                   summary.best_fixed, summary.best_fixed_by_episode)

# Print the ten designs of each frequency with the largest average improvement over SAA.
all_summaries = summarize(row -> true)
for frequency in keys(settings)
        println("\n$frequency: best designs over all episodes")
        for design in sort([design for design in keys(all_summaries) if design[1] == frequency], by = design -> all_summaries[design].difference)[1:min(10, end)]
                println("  ", format_design(design), " | ", format_summary(all_summaries[design]))
        end

end

# Pick the best design of each frequency on one half of the episodes and test it on the other half.
# The halves split the subsets by parity, then the start years into earlier and later.
splits = [("odd subsets", "even subsets", row -> isodd(row.subset)),
          ("even subsets", "odd subsets", row -> iseven(row.subset)),
          ("start years to 2018", "start years from 2019", row -> row.year <= 2018),
          ("start years from 2019", "start years to 2018", row -> row.year >= 2019)]
for (picking_name, testing_name, picking) in splits

        picking_summaries, testing_summaries = summarize(picking), summarize(row -> !picking(row))
        println("\nBest design picked on $picking_name and tested on $testing_name")
        for frequency in keys(settings)
                candidates = [design for design in keys(picking_summaries) if design[1] == frequency && haskey(testing_summaries, design)]
                isempty(candidates) && continue
                best = argmin(design -> picking_summaries[design].difference, candidates)
                println("  ", format_design(best), " | picked ", format_summary(picking_summaries[best]), "\n", " "^50, "| tested ", format_summary(testing_summaries[best]))
        end

end
