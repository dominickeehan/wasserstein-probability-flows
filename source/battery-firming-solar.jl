using Statistics, Dates, Printf, LinearAlgebra
using JuMP, Gurobi

include("weights.jl")
include("interior-point-WPF-weights.jl")
include("squared-WPF-weights.jl")

# Functions shared by train-and-test-battery-firming-solar.jl and
# train-and-test-battery-firming-solar-farms.jl, which train and test SAA, WPF11, WPF22, smoothing and
# windowing out of sample on firming a solar portfolio with a battery, a two-stage stochastic program.
#
# Lead days ahead the operator commits a delivery q_h for each hour of a test day and earns 1 per
# MWh committed. Once the day's output G is known, a battery (charged only from the solar output,
# half full at the start and at least half full at the end) shifts energy between hours, and each
# MWh short of the commitment costs a penalty p. The scenarios of a test day are the days of the
# last pool_years years within pool_half_width days of its day of the year, with this year's days in
# that window up to the decision. The loss is the regret against the commitment made with the day's
# output known.



# Each MWh committed earns 1 and each MWh short of the commitment costs one of these penalties.
penalties = [1.11, 1.33, 2.0]
η = 0.95  # One-way efficiency of the battery.

# Scenario pool and lead.
lead = 7
pool_years = 3
pool_half_width = 20

# First tuning_days test days only tune the parameters.
tuning_days = 34

# Grids of 15 parameters for each method. The WPF penalties are set on the pool of the last test day.
grid_size = 15
LogRange(start, stop, len) = exp.(LinRange(log(start), log(stop), len))
smoothing_rates = LogRange(0.001, 0.9, grid_size)
method_names = ["SAA"; fill("WPF11", grid_size); fill("WPF22", grid_size); fill("Smoothing", grid_size); fill("Windowing", grid_size)]

# WPF11 has the W_1 shift penalty with L1 distances and WPF22 the squared W_2 penalty with L2
# distances. Distances are between the days' clearness, a number, so L1 and L2 agree.
L1(ξ, ζ) = norm(ξ - ζ, 1)
L2(ξ, ζ) = norm(ξ - ζ, 2)

effective_size(weights) = 1 / sum(abs2, weights)

# Terminal WPF weights for the cost matrix C and penalty λ, as in interior_point_WPF_weights, loosening
# the tolerance of the interior-point method when it stops before convergence, as it can when many
# days have the same clearness.
function WPF_terminal_weights(C, λ)

        for tolerance in (1e-10, 1e-8, 1e-6, 1e-4)
                e = try interior_point_WPF(C, λ; tolerance = tolerance)[2] catch; continue end

                return e / sum(e)
        end
        error("WPF interior-point method stopped before convergence at every tolerance")
end

# Penalties of a WPF variant from where it keeps 1.5 effective days to where it keeps 95% of the
# pool, found by bisection on log λ. weights_at gives the weights of a penalty.
function WPF_penalty_grid(weights_at, N)

        function bisect(target)
                low, high = log(1e-8), log(1e10)
                for _ in 1:22; middle = (low + high) / 2; effective_size(weights_at(exp(middle))) < target ? (low = middle) : (high = middle); end

                return exp((low + high) / 2)
        end

        return LogRange(bisect(1.5), bisect(0.95 * N), grid_size)
end

# Haurwitz clear-sky energy (kWh/m²) of a day at latitude φ (degrees).
function clear_sky_energy(day, φ)

        δ = deg2rad(23.45) * sin(2π * (284 + dayofyear(day)) / 365)
        energy = 0.0
        for ω in deg2rad.(-180:1.25:180)
                cos_zenith = sin(deg2rad(φ)) * sin(δ) + cos(deg2rad(φ)) * cos(δ) * cos(ω)
                cos_zenith > 0 && (energy += 1098 * cos_zenith * exp(-0.057 / cos_zenith) * (1.25 / 15))
        end

        return energy / 1000
end

# Commitment q of every hour and battery operation for each scenario of the output G (scenarios ×
# hours), with u the shortfall of the commitment.
function firming_model(G, power, energy)

        N = size(G, 1)
        model = direct_model(Gurobi.Optimizer(Gurobi.Env(output_flag = 0)))
        set_silent(model)
        set_attribute(model, "Threads", 1)
        @variable(model, q[1:24] >= 0)
        @variable(model, 0 <= c[s = 1:N, h = 1:24] <= min(power, G[s, h]))
        @variable(model, 0 <= d[1:N, 1:24] <= power)
        @variable(model, 0 <= e[1:N, 1:24] <= energy)
        @variable(model, u[1:N, 1:24] >= 0)
        @constraint(model, [s = 1:N], e[s, 1] == energy / 2 + η * c[s, 1] - d[s, 1] / η)
        @constraint(model, [s = 1:N, h = 2:24], e[s, h] == e[s, h - 1] + η * c[s, h] - d[s, h] / η)
        @constraint(model, [s = 1:N], e[s, 24] >= energy / 2)
        @constraint(model, [s = 1:N, h = 1:24], u[s, h] >= q[h] - G[s, h] + c[s, h] - d[s, h])

        return model, q, u
end

# Newey-West standard error of the mean of x.
function HAC_standard_error(x)

        n, lags = length(x), floor(Int, 4 * (length(x) / 100)^(2 / 9))
        variance = sum(abs2, x .- mean(x)) / n
        for lag in 1:lags; variance += 2 * (1 - lag / (lags + 1)) * sum((x[t] - mean(x)) * (x[t - lag] - mean(x)) for t in (lag + 1):n) / n; end

        return sqrt(variance / n)
end

# Regrets (test days × methods × penalties) of every day_step-th day from pool_years years and 30
# days after the first day, for hourly output X (days × hours) and a battery of power (MW) and
# energy (MWh). The clearness of a day is its energy over the largest daily energy of the 30 days
# before it, and 0 if there was no output in those 31 days. With a latitude, every scenario day is
# rescaled to the capacity on the day of the decision. Capacity on a day is the 95th percentile,
# over the 60 days before it, of daily energy over clear-sky energy, at least a fifth of its median
# so that start-ups and outages do not give near-zero capacity.
function battery_firming_regrets(days, X, power, energy; day_step = 3, latitude = nothing)

        daily_energy = vec(sum(X, dims = 2))
        clearness = [(reference = max(daily_energy[i], maximum(daily_energy[max(1, i - 30):max(1, i - 1)])); reference > 0 ? daily_energy[i] / reference : 0.0) for i in eachindex(days)]
        if !isnothing(latitude)
                ratio = [daily_energy[i] / clear_sky_energy(days[i], latitude) for i in eachindex(days)]
                capacity = [quantile(ratio[max(1, i - 60):max(1, i - 1)], 0.95) for i in eachindex(days)]
                capacity = max.(capacity, 0.2 * median(capacity))
        end

        day_gap(day, other) = (gap = abs(dayofyear(day) - dayofyear(other)); min(gap, 365 - gap))
        pool(test_day) = [i for i in 1:(test_day - lead) if days[test_day] - days[i] <= Day(pool_years * 365 + 2 * pool_half_width) && day_gap(days[test_day], days[i]) <= pool_half_width]
        test_days = collect(findfirst(>=(days[1] + Year(pool_years) + Day(30)), days):day_step:length(days))

        last_pool = clearness[pool(test_days[end])]
        WPF11_penalties = WPF_penalty_grid(λ -> WPF_terminal_weights(WPF_distance_matrix(last_pool, L1), λ), length(last_pool))
        WPF22_penalties = WPF_penalty_grid(λ -> WPF_terminal_weights(W2_squared_WPF_costs(last_pool, L2), λ), length(last_pool))
        window_lengths = LogRange(1, pool_years * 365 + pool_half_width, grid_size)

        regrets = fill(NaN, length(test_days), length(method_names), length(penalties))
        Threads.@threads for test_index in eachindex(test_days)

                test_day = test_days[test_index]
                scenario_days = pool(test_day)
                N = length(scenario_days)
                # Days before the decision. A window always holds the latest scenario day, which can be more than
                # lead days back when the output has gaps.
                days_ago = [Dates.value(days[test_day - lead] - days[i]) for i in scenario_days]
                WPF11_costs, WPF22_costs = WPF_distance_matrix(clearness[scenario_days], L1), W2_squared_WPF_costs(clearness[scenario_days], L2)
                weights = [[fill(1 / N, N)];
                           [WPF_terminal_weights(WPF11_costs, λ) for λ in WPF11_penalties];
                           [WPF_terminal_weights(WPF22_costs, λ) for λ in WPF22_penalties];
                           [(1 - rate) .^ days_ago / sum((1 - rate) .^ days_ago) for rate in smoothing_rates];
                           [(days_ago .< max(window_length, minimum(days_ago) + 1)) / sum(days_ago .< max(window_length, minimum(days_ago) + 1)) for window_length in window_lengths]]

                scenarios = isnothing(latitude) ? X[scenario_days, :] : X[scenario_days, :] .* (capacity[test_day - lead] ./ capacity[scenario_days])
                plan, q, u = firming_model(scenarios, power, energy)
                check, q_check, u_check = firming_model(reshape(X[test_day, :], 1, 24), power, energy)
                for (penalty_index, penalty) in enumerate(penalties)

                        # Profit with the day's output known.
                        for hour in 1:24; if is_fixed(q_check[hour]); unfix(q_check[hour]); set_lower_bound(q_check[hour], 0); end; end
                        @objective(check, Max, sum(q_check) - penalty * sum(u_check))
                        optimize!(check)
                        best_profit = objective_value(check)

                        # Commit with each method's weights and run the battery on the day's output.
                        for (method_index, w) in enumerate(weights)
                                @objective(plan, Max, sum(q) - penalty * sum(w[s] * u[s, hour] for s in 1:N, hour in 1:24))
                                optimize!(plan)
                                commitment = value.(q)
                                for hour in 1:24; fix(q_check[hour], commitment[hour]; force = true); end
                                @objective(check, Max, sum(q_check) - penalty * sum(u_check))
                                optimize!(check)
                                regrets[test_index, method_index, penalty_index] = best_profit - objective_value(check)

                        end
                end
        end

        return test_days, regrets
end

# Result rows of one run. For each penalty and method, the mean regret with the parameter of
# smallest mean regret over the earlier test days (from test day tuning_days + 1 on), its change
# from SAA and from smoothing, and the HAC t statistic of its difference from smoothing.
function tuned_results(label, days, test_days, regrets)

        rows = []
        scored = (tuning_days + 1):length(test_days)
        for (penalty_index, penalty) in enumerate(penalties)

                R = regrets[:, :, penalty_index]
                tuned = Dict(method => (columns = findall(==(method), method_names); [R[t, columns[argmin(vec(mean(R[1:(t - 1), columns], dims = 1)))]] for t in scored]) for method in unique(method_names))
                for method in unique(method_names)
                        difference = tuned[method] .- tuned["Smoothing"]
                        push!(rows, (; label..., penalty = penalty, method = method, regret = mean(tuned[method]),
                                     change_from_SAA = 100 * (mean(tuned[method]) / mean(tuned["SAA"]) - 1),
                                     change_from_smoothing = 100 * (mean(tuned[method]) / mean(tuned["Smoothing"]) - 1),
                                     t_statistic_against_smoothing = method == "Smoothing" ? NaN : mean(difference) / HAC_standard_error(difference),
                                     first_scored_day = days[test_days[first(scored)]], last_scored_day = days[test_days[end]], scored_days = length(scored)))
                        @printf("%s penalty %.2f %-9s regret %10.3f, %+6.1f%% from SAA, %+6.1f%% from smoothing\n", join(values(label), " "), penalty, method, mean(tuned[method]),
                                100 * (mean(tuned[method]) / mean(tuned["SAA"]) - 1), 100 * (mean(tuned[method]) / mean(tuned["Smoothing"]) - 1))

                end
        end

        return rows
end
