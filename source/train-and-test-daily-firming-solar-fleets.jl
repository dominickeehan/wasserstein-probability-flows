using CSV

include("battery-firming-solar.jl")

# Trains and tests SAA, WPF11, WPF22, smoothing and windowing out of sample on committing the daily
# energy of a solar fleet, for the 32 fast-growing fleets in data/solar-output-*.csv (from
# download-solar-output.jl). This is the problem of battery-firming-solar.jl with a battery large
# enough to move energy freely within the day, so it needs no linear program and runs on every
# fleet. Each fleet is run on its output and on its output rescaled to its capacity on the day of
# the decision. Saves the results to data/train-and-test-daily-firming-solar-fleets.csv after every fleet.
# Run as julia -t 18 source/train-and-test-daily-firming-solar-fleets.jl.



# Fleets with the latitudes (degrees) of their solar capacity for the clear-sky energy of the rescaling.
fleets = [("South-Australia", -34.9), ("New-South-Wales", -33.5), ("Queensland", -26.5), ("Victoria", -37.5), ("Tasmania", -42.0),
          ("France", 46.5), ("Germany-50Hertz", 52.5), ("Germany-Amprion", 50.8), ("Germany-TenneT", 50.0), ("Germany-TransnetBW", 48.7),
          ("Belgium", 50.8), ("Great-Britain", 52.3), ("Denmark-East", 55.5), ("Denmark-West", 56.0), ("Switzerland", 46.9),
          ("Portugal", 39.0), ("Hungary", 47.2), ("Czechia", 49.8), ("Romania", 45.0), ("Greece", 39.0), ("Bulgaria", 42.6),
          ("California", 36.5), ("Texas", 31.0), ("Midcontinent", 37.0), ("Nevada", 36.0), ("New-Mexico", 34.8), ("New-England", 42.3),
          ("PacifiCorp-East", 38.5), ("Brazil-Northeast", -9.5), ("Brazil-Southeast", -19.0), ("Chugoku", 34.6), ("Kyushu", 32.8)]

# Every third day is a test day.
day_step = 3



# Regrets (test days × methods × penalties × 2) of every day_step-th day from pool_years years and
# 30 days after the first day, for hourly output X (days × hours), on the output and on the output
# rescaled to the capacity on the day of the decision. Lead days ahead the operator commits the
# energy q of a test day and earns 1 per MWh committed, and each MWh short of the commitment once
# the day's energy G is known costs a penalty p. Its profit q - p (q - G)^+ is largest in
# expectation at the smallest scenario energy whose cumulative weight reaches 1 / p, and its regret
# against committing G is (G - q)^+ + (p - 1) (q - G)^+. Scenario pools, clearness, capacity,
# weights and parameter grids are those of battery_firming_regrets.
function daily_firming_regrets(days, X, latitude; day_step = 3)

        daily_energy = vec(sum(X, dims = 2))
        clearness = [(reference = max(daily_energy[i], maximum(daily_energy[max(1, i - 30):max(1, i - 1)])); reference > 0 ? daily_energy[i] / reference : 0.0) for i in eachindex(days)]
        ratio = [daily_energy[i] / clear_sky_energy(days[i], latitude) for i in eachindex(days)]
        capacity = [quantile(ratio[max(1, i - 60):max(1, i - 1)], 0.95) for i in eachindex(days)]
        capacity = max.(capacity, 0.2 * median(capacity))

        day_gap(day, other) = (gap = abs(dayofyear(day) - dayofyear(other)); min(gap, 365 - gap))
        pool(test_day) = [i for i in 1:(test_day - lead) if days[test_day] - days[i] <= Day(pool_years * 365 + 2 * pool_half_width) && day_gap(days[test_day], days[i]) <= pool_half_width]
        test_days = collect(findfirst(>=(days[1] + Year(pool_years) + Day(30)), days):day_step:length(days))

        last_pool = clearness[pool(test_days[end])]
        WPF11_penalties = WPF_penalty_grid(λ -> WPF_terminal_weights(WPF_distance_matrix(last_pool, L1), λ), length(last_pool))
        WPF22_penalties = WPF_penalty_grid(λ -> WPF_terminal_weights(W2_squared_WPF_costs(last_pool, L2), λ), length(last_pool))
        window_lengths = LogRange(1, pool_years * 365 + pool_half_width, grid_size)

        regrets = fill(NaN, length(test_days), length(method_names), length(penalties), 2)
        Threads.@threads for test_index in eachindex(test_days)

                test_day = test_days[test_index]
                scenario_days = pool(test_day)
                N = length(scenario_days)
                days_ago = [Dates.value(days[test_day - lead] - days[i]) for i in scenario_days]
                WPF11_costs, WPF22_costs = WPF_distance_matrix(clearness[scenario_days], L1), W2_squared_WPF_costs(clearness[scenario_days], L2)
                weights = [[fill(1 / N, N)];
                           [WPF_terminal_weights(WPF11_costs, λ) for λ in WPF11_penalties];
                           [WPF_terminal_weights(WPF22_costs, λ) for λ in WPF22_penalties];
                           [(1 - rate) .^ days_ago / sum((1 - rate) .^ days_ago) for rate in smoothing_rates];
                           [(days_ago .< max(window_length, minimum(days_ago) + 1)) / sum(days_ago .< max(window_length, minimum(days_ago) + 1)) for window_length in window_lengths]]

                # Commit with each method's weights on the scenarios as they are and rescaled.
                rescaled_scenarios = daily_energy[scenario_days] .* (capacity[test_day - lead] ./ capacity[scenario_days])
                for (scenarios_index, scenarios) in enumerate((daily_energy[scenario_days], rescaled_scenarios))

                        order = sortperm(scenarios)
                        for (method_index, w) in enumerate(weights), (penalty_index, penalty) in enumerate(penalties)
                                commitment = scenarios[order[findfirst(>=(1 / penalty - 1e-12), cumsum(w[order]))]]
                                regrets[test_index, method_index, penalty_index, scenarios_index] = max(daily_energy[test_day] - commitment, 0) + (penalty - 1) * max(commitment - daily_energy[test_day], 0)
                        end

                end
        end

        return test_days, regrets
end



results = []
for (fleet, latitude) in fleets

        file = CSV.File("data/solar-output-$fleet.csv")
        days = collect(file.Date)
        X = max.(reduce(hcat, [collect(Float64, getproperty(file, Symbol(hour))) for hour in 0:23]), 0.0)
        test_days, regrets = daily_firming_regrets(days, X, latitude; day_step = day_step)
        for (scenarios_index, rescaled) in enumerate((false, true)); append!(results, tuned_results((fleet = fleet, rescaled = rescaled), days, test_days, regrets[:, :, :, scenarios_index])); end
        CSV.write("data/train-and-test-daily-firming-solar-fleets.csv", results)
end
