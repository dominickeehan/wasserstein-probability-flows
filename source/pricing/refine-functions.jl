# W2-DRO price, DLBA weights for W2, simple benchmarks and WPF11 with a penalty λ[k] for every price change. One product at a time.
using LinearAlgebra
include("../interior-point-WPF-weights.jl")
include("counted-WPF.jl")

# Price maximizing worst-case expected profit over the type-2 Wasserstein ball of radius ε around prices v (increasing) with weights q. An adversary moves
# mass from v[i] ≥ x to just below x at cost (v[i] - x)^2. With u = v[b] - x and x between two neighbouring prices the worst-case profit is the largest over b of
#       (m - u) (M - 2B / u - E / u^2),
# where m = v[b] - c, M is the weight at or above x, B = Σ q[i] (v[b] - v[i]) and E = ε^2 - Σ q[i] (v[b] - v[i])^2 over the prices from x to v[b].
# Its stationary points solve M u^3 - (2 B m - E) u - 2 E m = 0.
function W2_DRO_price(v, q, ε, c)

        best, x, K = 1e-12, Inf, length(v)
        @inbounds for b in 1:K

                v[b] <= c && continue
                m = v[b] - c; M = 0.0; B = 0.0; E = ε^2
                for i in (b + 1):K; M += q[i]; end
                value(u) = u <= 0 ? (E <= 0 ? m * M : -Inf) : (m - u) * (M - 2B / u - E / u^2)
                for k in b:-1:1

                        g = v[b] - v[k]; M += q[k]; B += q[k] * g; E -= q[k] * g^2
                        low, high = g, v[b] - max(c, k == 1 ? c : v[k - 1])
                        if low <= high && M > 0
                                consider(u) = (z = value(u); if z > best; best, x = z, v[b] - u; end)
                                consider(low); consider(high)
                                P, Q = -(2B * m - E) / M, -2E * m / M; Δ = (Q / 2)^2 + (P / 3)^3
                                if Δ >= 0; u = cbrt(-Q / 2 + sqrt(Δ)) + cbrt(-Q / 2 - sqrt(Δ)); low < u < high && consider(u)
                                else; h = 2 * sqrt(-P / 3); θ = acos(clamp(3Q / (P * h), -1, 1)) / 3; for j in 0:2; u = h * cos(θ - 2π * j / 3); low < u < high && consider(u); end; end
                        end
                        v[k] <= c && break

                end

        end

        return x, best
end

# DLBA weights for W2. They maximize (1 - (ρ╱ε) √(Σ w age^2))^4 / Σ w^2 and are proportional to (1 - h age^2)₊ for the best h.
function W2_DLBA_weights(T, ρ╱ε)

        if ρ╱ε == 0; return fill(1 / T, T); end
        if ρ╱ε >= 1; return [t == T ? 1.0 : 0.0 for t in 1:T]; end
        S2, S4 = cumsum([a^2 for a in 1.0:T]), cumsum([a^4 for a in 1.0:T])
        function objective(h); n = h * T^2 < 1 ? T : min(T, ceil(Int, 1 / sqrt(h)) - 1); n < 1 && return -Inf; s = n - h * S2[n]; d = 1 - ρ╱ε * sqrt((S2[n] - h * S4[n]) / s); return d <= 0 ? -Inf : 4 * log(d) - log((n - 2h * S2[n] + h^2 * S4[n]) / s^2); end
        grid = [0.0; 10 .^ range(-8, log10(0.9999), 800)]; i = argmax(objective.(grid)); lo, hi = grid[max(1, i - 1)], grid[min(end, i + 1)]
        for _ in 1:60; a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo); objective(a) > objective(b) ? (hi = b) : (lo = a); end
        h = objective((lo + hi) / 2) >= objective(grid[i]) ? (lo + hi) / 2 : grid[i]; w = [max(0.0, 1 - h * (T - t + 1)^2) for t in 1:T]

        return w ./ sum(w)
end

# Best price for weights on past prices, the lower one in a tie. Inf does not sell.
function best_price(p, w, c)

        order = sortperm(p); tail, best, x, i = sum(w), 0.0, Inf, 1
        @inbounds while i <= length(p)
                u, mass = p[order[i]], 0.0
                while i <= length(p) && p[order[i]] <= u + 1e-9; mass += w[order[i]]; i += 1; end
                if (u - c) * tail > best + 1e-12; best, x = (u - c) * tail, u; end
                tail -= mass
        end

        return x
end

# Most common of the last s prices, the most recent one in a tie.
function common_price(p, s); last_s = p[max(1, end - s + 1):end]; n = [count(==(z), last_s) for z in last_s]; return last_s[findlast(==(maximum(n)), n)]; end

# Weights on weeks whose previous price was close to the current price, exp(-|ξ[t-1] - ξ[T]| / h). h = 0 keeps the closest ones only.
function similar_weights(p, h); d = [abs(p[t - 1] - p[end]) for t in 2:length(p)]; d .-= minimum(d); w = h == 0 ? Float64.(d .< 1e-9) : exp.(-d ./ h); return [0.0; w ./ sum(w)]; end



# Runs of equal consecutive prices with their values, lengths and first weeks.
function price_runs(p); starts = [i for i in eachindex(p) if i == 1 || p[i] != p[i - 1]]; return p[starts], Float64.(diff([starts; length(p) + 1])), starts; end

# WPF11 weights and flows of the runs when the shift at the change from run k to k + 1 has penalty λ[k]. The distribution only shifts at price changes, which changes
# nothing for a constant λ. Moving from run i to run j costs |v[i] - v[j]| min(λ[i], ..., λ[j-1]).
const failures = Threads.Atomic{Int}(0)
function varying_WPF(v, counts, λ)

        R = length(v); if R == 1; return [1.0], zeros(1, 1); end
        C = zeros(R, R); for i in 1:(R - 1); small = Inf; for j in (i + 1):R; small = min(small, λ[j - 1]); C[i, j] = C[j, i] = abs(v[i] - v[j]) * small; end; end
        m = maximum(counts)
        for ρ in (1e-10, 1e-7), tolerance in (1e-10, 1e-8, 1e-6)
                try; s, e, G, x = counted_WPF(C, 1 / m, counts ./ m; tolerance = tolerance, ρ = ρ); return max.(e, 0.0) ./ sum(max.(e, 0.0)), G; catch; end
        end
        Threads.atomic_add!(failures, 1)

        return counts ./ sum(counts), zeros(R, R)
end

# Size of the shift at every price change, with each flow moving where its penalty is smallest (spread evenly over ties).
function shift_sizes(v, G, λ)

        R = length(v); S = zeros(R - 1)
        for i in 1:(R - 1), j in (i + 1):R; G[i, j] * abs(v[i] - v[j]) < 1e-12 && continue; small = minimum(view(λ, i:(j - 1))); at = [k for k in i:(j - 1) if λ[k] <= small * (1 + 1e-9)]; S[at] .+= G[i, j] * abs(v[i] - v[j]) / length(at); end

        return S
end

# Fits the open λ[k] with the flows. A shift of size S is exponential with rate λ[k], and one prior observation of size 1 / λ0 gives λ[k] = λ0 / (1 + λ0 S).
function fitted_WPF(v, counts, λ0, λ, open; updates = 3)

        λ = copy(λ); λ[open] .= λ0; w, G = varying_WPF(v, counts, λ)
        if isempty(λ) || !any(open); return w, λ; end
        for _ in 1:updates; S = shift_sizes(v, G, λ); λ[open] .= λ0 ./ (1 .+ λ0 .* S[open]); w, G = varying_WPF(v, counts, λ); end

        return w, λ
end
