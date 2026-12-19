# Price maximizing worst-case expected profit over the type-1 Wasserstein ball of radius ε around weighted past prices,
#       max_x min_Q { (x - c) Q(ζ ≥ x) : W1(Q, Σ_i w[i] δ(ξ[i])) ≤ ε }.
# An adversary only gains by moving mass from ξ[i] ≥ x to just below x, at cost ξ[i] - x. The dual gives
#       min_Q Q(ζ ≥ x) = max_b { Σ_i w[i] min(1, (ξ[i] - x)₊ / (ξ[b] - x)) - ε / (ξ[b] - x) }.
# With u = ξ[b] - x and x between two neighbouring past prices this is M - E / u, where M is the weight at or above x and
# E = ε + Σ_{i : x ≤ ξ[i] ≤ ξ[b]} w[i] (ξ[b] - ξ[i]). Profit (ξ[b] - c - u)(M - E / u) is concave in u with maximizer √((ξ[b] - c) E / M).

# Takes increasing distinct prices v with weights q.
function W1_DRO_price(v, q, ε, c)

        best, x = 1e-12, Inf
        K = length(v)
        @inbounds for b in 1:K

                v[b] <= c && continue
                M = 0.0
                for i in (b + 1):K; M += q[i]; end
                E = ε
                for k in b:-1:1

                        M += q[k]; E += q[k] * (v[b] - v[k])
                        low, high = v[b] - v[k], v[b] - max(c, k == 1 ? c : v[k - 1])
                        if low > high || M <= 0; v[k] <= c && break; continue; end
                        u = clamp(sqrt((v[b] - c) * E / M), low, high)
                        value = (v[b] - c - u) * (E == 0 ? M : M - E / u)
                        if value > best; best, x = value, v[b] - u; end
                        v[k] <= c && break

                end

        end

        return x, best
end

# DLBA weights for W1. Maximizing (1 - (ρ╱ε) Σ w age) / ‖ w ‖ over w ≥ 0 gives w proportional to (1 - (ρ╱ε) age)₊.
function W1_DLBA_weights(T, ρ╱ε)

        if ρ╱ε >= 1; return [t == T ? 1.0 : 0.0 for t in 1:T]; end
        w = [max(0.0, 1 - ρ╱ε * (T - t + 1)) for t in 1:T]

        return w ./ sum(w)
end
