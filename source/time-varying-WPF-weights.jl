# Wasserstein probability flow weights with a penalty λ[t] on the shift from period t to t + 1, for
# the W_1 penalty of WPF_weights in weights.jl and the W_2^2 penalty of squared-WPF-weights.jl.
# Needs WPF_distance_matrix from weights.jl and interior_point_WPF from interior-point-WPF-weights.jl.



# Cost of moving mass from observation i to a later observation j under Σ_t λ[t] W_1(P_t, P_{t+1}).
# The mass moves in one jump at the step of smallest penalty, so it costs d(i, j) min_{i ≤ t < j} λ[t].
function time_varying_W1_WPF_costs(observations, λ, WPF_norm)

        T = length(observations)
        D = WPF_distance_matrix(observations, WPF_norm)
        costs = zeros(T, T)
        for i in 1:(T - 1)
                smallest = Inf
                for j in (i + 1):T; smallest = min(smallest, λ[j - 1]); costs[i, j] = costs[j, i] = D[i, j] * smallest; end

        end

        return costs
end

# Cost of moving mass from observation i to a later observation j under Σ_t λ[t] W_2(P_t, P_{t+1})^2.
# The cheapest path moves a share of d(i, j) proportional to 1 / λ[t] in step t, so it costs
#       d(i, j)^2 / Σ_{i ≤ t < j} 1 / λ[t].
# A constant λ gives λ times the costs of W2_squared_WPF_costs.
function time_varying_W2_squared_WPF_costs(observations, λ, WPF_norm)

        T = length(observations)
        D = WPF_distance_matrix(observations, WPF_norm)
        costs = zeros(T, T)
        for i in 1:(T - 1)
                total = 0.0
                for j in (i + 1):T; total += 1 / λ[j - 1]; costs[i, j] = costs[j, i] = D[i, j]^2 / total; end

        end

        return costs
end

# Terminal weights for the penalties λ[1], ..., λ[T - 1] of the T - 1 shifts, with the W_2^2 penalty
# if squared is true and the W_1 penalty otherwise.
function time_varying_WPF_weights(observations, λ, WPF_norm; squared = false)

        T = length(observations)
        if all(λ .== Inf); return fill(1 / T, T); end
        if all(λ .== 0); weights = zeros(T); weights[end] = 1; return weights; end

        costs = squared ? time_varying_W2_squared_WPF_costs(observations, λ, WPF_norm) : time_varying_W1_WPF_costs(observations, λ, WPF_norm)
        e = interior_point_WPF(costs, 1.0)[2]

        return e / sum(e)
end
