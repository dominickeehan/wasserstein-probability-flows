using Random, Distributions, Statistics
using LinearAlgebra

include("sparse-interior-point-WPF-weights.jl")

# Functions of the train-and-test-newsvendor.jl script.



# Each repetition has a history of history_length demands. A method is trained on the last
# training_length periods of its history and then orders once for the next period.
const history_length = 300
const training_length = 100
const past_lengths = (history_length - training_length):history_length  # Demands known to each training order and then to the test order.

const underage_cost = 4.0
const overage_cost = 1.0
const q = underage_cost / (underage_cost + overage_cost)  # Critical ratio.
const σ = 20.0  # Standard deviation of each mode in every dimension.

logrange30(start, stop) = exp.(range(log(start), log(stop), length = 30))



# Demands of a history with a row for each period, and the means of the modes in its last period and
# in the next with a row for each mode. Mode i starts at i * (100, ..., 100). Each period draws its
# demand from a mode chosen uniformly at random and then every mode shifts by shift_size times a
# standard normal draw. A repetition has the same draws at every shift size.
function simulate(repetition, dimensions, modes, shift_size)

        rng = Xoshiro(repetition)
        means = [100.0 * i for i in 1:modes, dimension in 1:dimensions]
        last_means = copy(means)
        demands = zeros(history_length, dimensions)
        for t in 1:history_length
                demands[t, :] = means[rand(rng, 1:modes), :] + σ * randn(rng, dimensions)
                last_means = copy(means)
                means += shift_size * randn(rng, modes, dimensions)

        end

        return demands, last_means, means
end


# Newsvendor loss of an order for each dimension.
newsvendor_loss(order, demand) = sum(underage_cost * max(demand[i] - order[i], 0) + overage_cost * max(order[i] - demand[i], 0) for i in eachindex(order))

# Expected newsvendor loss when demand is an equal mixture of normals with a row of means for each
# mode and standard deviation s in every dimension. For one normal and z = (order[i] - mean) / s the
# loss of dimension i is
#       s * (underage_cost * (φ(z) - z * (1 - Φ(z))) + overage_cost * (φ(z) + z * Φ(z))).
function expected_newsvendor_loss(order, means, s)

        loss = 0.0
        for i in axes(means, 2), mode in axes(means, 1)
                z = (order[i] - means[mode, i]) / s
                φ, Φ = pdf(Normal(), z), cdf(Normal(), z)
                loss += s * (underage_cost * (φ - z * (1 - Φ)) + overage_cost * (φ + z * Φ)) / size(means, 1)

        end

        return loss
end

# Expected cost of an oracle that knows the distribution of the next demand. Bisection finds the
# critical quantile of each dimension.
function oracle_cost(next_means)

        order = zeros(size(next_means, 2))
        for i in eachindex(order)
                lower, upper = minimum(next_means[:, i]) - 10σ, maximum(next_means[:, i]) + 10σ
                for _ in 1:60
                        middle = (lower + upper) / 2
                        if mean(cdf(Normal(μ, σ), middle) for μ in next_means[:, i]) < q; lower = middle; else upper = middle; end

                end
                order[i] = (lower + upper) / 2

        end

        return expected_newsvendor_loss(order, next_means, σ)
end



# Smallest demand whose cumulative weight reaches the critical ratio in each dimension, which is the
# newsvendor order of the weighted sample. Column i of sorted sorts the demands of dimension i. The
# small margin keeps rounding from deciding between two demands when a cumulative weight equals q.
function newsvendor_order(demands, sorted, weights)

        order = zeros(size(sorted, 2))
        level = (q - 1e-9) * sum(weights)
        for i in eachindex(order)
                cumulative_weight = 0.0
                for t in view(sorted, :, i)
                        cumulative_weight += weights[t]
                        if cumulative_weight >= level; order[i] = demands[t, i]; break; end

                end

        end

        return order
end

windowing_weights(T, window_size) = [t > T - window_size ? 1.0 : 0.0 for t in 1:T]
smoothing_weights(T, α) = α == 1 ? windowing_weights(T, 1) : [(1 - α)^(T - t) for t in 1:T]

# DLBA weights for W2. They maximize (1 - (ρ╱ε) √(Σ_t w[t] age[t]^2))^4 / Σ_t w[t]^2 and are
# proportional to (1 - h age[t]^2)₊ for the best h, which a line search finds.
function DLBA_weights(T, ρ╱ε)

        if ρ╱ε == 0; return fill(1 / T, T); end
        if ρ╱ε >= 1; return windowing_weights(T, 1); end

        weights(h) = (w = [max(1 - h * (T - t + 1)^2, 0.0) for t in 1:T]; w / sum(w))
        function objective(h)
                w = weights(h)
                bracket = 1 - ρ╱ε * sqrt(sum(w[t] * (T - t + 1)^2 for t in 1:T))
                return bracket <= 0 ? -Inf : 4 * log(bracket) - log(sum(abs2, w))
        end

        horizons = [0.0; exp10.(range(-8, log10(0.9999), length = 400))]
        best = argmax(objective.(horizons))
        lower, upper = horizons[max(best - 1, 1)], horizons[min(best + 1, end)]
        for _ in 1:40
                left, right = lower + (upper - lower) / 3, upper - (upper - lower) / 3
                if objective(left) > objective(right); upper = right; else lower = left; end

        end

        return weights((lower + upper) / 2)
end

# Kalman filter for demands that are a normal random walk plus normal noise in each dimension. The
# variance of a shift is ratio times the variance of the noise. Returns the order for the period
# after each number of past demands, the critical quantile of the normal distribution predicted for
# its demand. The noise variance has its maximum likelihood estimate, the average of the squared
# prediction errors over their variances for a noise variance of one. With an infinite ratio the
# predicted mean is the last demand.
function Kalman_filter_orders(demands, ratio)

        orders = zeros(length(past_lengths), size(demands, 2))
        for i in axes(demands, 2)

                level, level_variance = demands[1, i], 1.0  # Estimate of the mean from the first demand.
                scaled_errors = 0.0
                for T in 2:history_length

                        # Prediction of demand T, its error and the update of the level.
                        error = demands[T, i] - level
                        if ratio == Inf
                                level = demands[T, i]
                                scaled_errors += error^2
                                deviation = sqrt(scaled_errors / (T - 1))
                        else
                                predicted_variance = level_variance + ratio
                                scaled_errors += error^2 / (predicted_variance + 1)
                                gain = predicted_variance / (predicted_variance + 1)
                                level += gain * error
                                level_variance = gain
                                deviation = sqrt(scaled_errors / (T - 1) * (level_variance + ratio + 1))
                        end
                        if T >= first(past_lengths); orders[T - first(past_lengths) + 1, i] = level + deviation * quantile(Normal(), q); end

                end

        end

        return orders
end



# Parameters of each method. Windowing, smoothing, DLBA and the WPFs all range from the last demand
# only to SAA. DLBA has a radius for each ratio ρ╱ε, and radius r raises its weighted newsvendor
# order in every dimension by
#       (underage_cost - overage_cost) * r / (2 * sqrt(dimensions * underage_cost * overage_cost)).
const window_sizes = unique(ceil.(Int, logrange30(1, history_length)))
const smoothing_parameters = [0.0; logrange30(1e-3, 1)]
const DLBA_ratios = [0.0; logrange30(1e-4, 1)]
const DLBA_radii = [0.0; logrange30(1, 1e3)]
const shift_ratios = [0.0; logrange30(1e-4, 1e2); Inf]
const DLBA_weight_table = [DLBA_weights(T, ρ╱ε) for T in past_lengths, ρ╱ε in DLBA_ratios]

# Shift penalties λ of the WPFs besides 0 and ∞. L1 distances add up over the dimensions, so those
# of WPF11 are divided by the number of dimensions.
WPF11_penalties(dimensions) = logrange30(1e-2, 1e1) ./ dimensions
const WPF22_penalties = logrange30(1e-4, 1)

# Costs of moving mass between demands. WPF11 has the L1 distance and WPF22 the squared L2 distance
# over the time between.
WPF11_costs(demands) = [norm(demands[t, :] - demands[s, :], 1) for t in axes(demands, 1), s in axes(demands, 1)]
WPF22_costs(demands) = [t == s ? 0.0 : norm(demands[t, :] - demands[s, :], 2)^2 / abs(t - s) for t in axes(demands, 1), s in axes(demands, 1)]

# Orders of a WPF for every number of past demands and shift penalty, from λ = 0 (last demand) to
# λ = ∞ (SAA).
function WPF_orders(demands, sorted, D, λs)

        orders = zeros(length(past_lengths), length(λs) + 2, size(demands, 2))
        for (index, T) in enumerate(past_lengths)
                orders[index, 1, :] = demands[T, :]
                orders[index, end, :] = newsvendor_order(demands, sorted[index], ones(T))

        end
        for (k, λ) in enumerate(λs)
                flows = interior_point_WPF_rolling(D, λ, past_lengths)
                for index in eachindex(past_lengths); orders[index, k + 1, :] = newsvendor_order(demands, sorted[index], max.(flows[index], 0)); end

        end

        return orders
end

# Orders of the methods other than the WPFs for every number of past demands and parameter.
function comparator_orders(demands, sorted)

        dimensions = size(demands, 2)
        weighted_orders(weights, parameters) = [newsvendor_order(demands, sorted[index], weights(T, parameter))[i] for (index, T) in enumerate(past_lengths), parameter in parameters, i in 1:dimensions]
        DLBA_base = [newsvendor_order(demands, sorted[index], DLBA_weight_table[index, k])[i] for index in eachindex(past_lengths), k in eachindex(DLBA_ratios), i in 1:dimensions]
        DLBA_shifts = (underage_cost - overage_cost) / (2 * sqrt(dimensions * underage_cost * overage_cost)) .* DLBA_radii

        return ["SAA" => weighted_orders(windowing_weights, [history_length]),
                "Last demand" => weighted_orders(windowing_weights, [1]),
                "Windowing" => weighted_orders(windowing_weights, window_sizes),
                "Smoothing" => weighted_orders(smoothing_weights, smoothing_parameters),
                "DLBA" => reduce(hcat, [DLBA_base .+ shift for shift in DLBA_shifts]),
                "Kalman filter" => permutedims(stack([Kalman_filter_orders(demands, ratio) for ratio in shift_ratios]), (1, 3, 2))]
end

# Total training cost and expected test cost of every parameter from its orders.
function training_and_test_costs(orders, demands, last_means, shift_size)

        parameters = axes(orders, 2)
        training_costs = [sum(newsvendor_loss(view(orders, index, k, :), view(demands, past_lengths[index] + 1, :)) for index in 1:training_length) for k in parameters]

        # Next mode means are the last means plus a shift, so demand has variance σ^2 + shift_size^2
        # around the last means.
        test_costs = [expected_newsvendor_loss(view(orders, training_length + 1, k, :), last_means, sqrt(σ^2 + shift_size^2)) for k in parameters]

        return training_costs, test_costs
end

# Parameter of lowest total training cost. Ties take the middle one.
function trained_parameter(training_costs)

        tied = findall(<=(minimum(training_costs) * (1 + 1e-12)), training_costs)

        return tied[(length(tied) + 1) ÷ 2]
end



# Expected test cost and trained parameter of each method in one repetition, and the oracle's cost.
# The comparators run with WPF11.
function train_and_test(WPF, repetition, dimensions, modes, shift_size)

        demands, last_means, next_means = simulate(repetition, dimensions, modes, shift_size)
        sorted = [stack([sortperm(demands[1:T, i]) for i in 1:dimensions]) for T in past_lengths]

        if WPF == "WPF11"
                orders = [comparator_orders(demands, sorted); "WPF11" => WPF_orders(demands, sorted, WPF11_costs(demands), WPF11_penalties(dimensions))]
        else
                orders = ["WPF22" => WPF_orders(demands, sorted, WPF22_costs(demands), WPF22_penalties)]
        end

        results = [(method = "Oracle", cost = oracle_cost(next_means), parameter = 1)]
        for (method, method_orders) in orders
                training_costs, test_costs = training_and_test_costs(method_orders, demands, last_means, shift_size)
                parameter = trained_parameter(training_costs)
                push!(results, (; method, cost = test_costs[parameter], parameter))

        end

        return results
end
