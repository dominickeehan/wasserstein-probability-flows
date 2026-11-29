# Demand processes for sweep-ex-post-demand-processes-newsvendor.jl and
# train-and-test-demand-processes-newsvendor.jl, and the functions that simulate them.



# Demand process of the Table 2 and Table 3 scripts. Mode k of K starts at 100k in every dimension
# and its mean shifts by τ(k, K) times a draw of shift_shape each period. Demand is a mode chosen
# with probabilities w(K) plus σ(k, K) times a draw of noise_shape. Each shape has mean 0 and
# variance 1 in every dimension. The other fields make the process messier and do nothing at these values.
base = (τ = (k, K) -> 15.0,             # Standard deviation of each shift of mode k.
        shift_shape = :normal,
        σ = (k, K) -> 20.0,             # Standard deviation of demand around mode k.
        noise_shape = :normal,
        w = K -> fill(1 / K, K),        # Starting probabilities of the modes.
        δ = (k, K) -> 0.0,              # Drift of mode k per period in every dimension.
        φ = 1.0,                        # Fraction of each mode's distance from its start kept per period.
        ρ = 0.0,                        # Correlation of the shifts of different modes.
        p = 0.0, J = 0.0,               # Probability and standard deviation of a jump of each mode per period.
        Δ = 0.0, q = 0.0,               # Offset of each mode's second regime and its switching probability.
        A = 0.0, P = 12,                # Amplitude and period of a seasonal shift with phases spread over modes.
        η = 0.0)                        # Standard deviation of each period's shift of the mode logits.

# Factors spread geometrically from 1/r for mode 1 to r for mode K.
spread(r, k, K) = K == 1 ? 1.0 : r^(2 * (k - 1) / (K - 1) - 1)

# Probabilities falling by a factor r from each mode to the next.
geometric_weights(r, K) = r .^ -(0:(K - 1)) / sum(r .^ -(0:(K - 1)))

# Messier processes and their strengths. Jumps keep the shift variance of the base process, as
# 5^2 + p J^2 = 15^2. Modes with sparse jumps, regime switching or seasons do not shift otherwise.
processes = [("Base", "", base),
             ("Drift speeds", "r = 2", merge(base, (τ = (k, K) -> 15 * spread(2, k, K),))),
             ("Drift speeds", "r = 4", merge(base, (τ = (k, K) -> 15 * spread(4, k, K),))),
             ("Static modes", "odd k", merge(base, (τ = (k, K) -> isodd(k) ? 0.0 : 15 * sqrt(2),))),
             ("Noise widths", "r = 2", merge(base, (σ = (k, K) -> 20 * spread(2, k, K),))),
             ("Noise widths", "r = 3", merge(base, (σ = (k, K) -> 20 * spread(3, k, K),))),
             ("Unequal weights", "r = 2", merge(base, (w = K -> geometric_weights(2.0, K),))),
             ("Unequal weights", "r = 4", merge(base, (w = K -> geometric_weights(4.0, K),))),
             ("Drifting weights", "η = 0.2", merge(base, (η = 0.2,))),
             ("Drifting weights", "η = 0.5", merge(base, (η = 0.5,))),
             ("Jumps", "p = 0.02", merge(base, (τ = (k, K) -> 5.0, p = 0.02, J = 100.0))),
             ("Jumps", "p = 0.08", merge(base, (τ = (k, K) -> 5.0, p = 0.08, J = 50.0))),
             ("Sparse jumps", "p = 0.01", merge(base, (τ = (k, K) -> 0.0, p = 0.01, J = 100.0))),
             ("Sparse jumps", "p = 0.03", merge(base, (τ = (k, K) -> 0.0, p = 0.03, J = 100.0))),
             ("Heavy-tailed shifts", "t3", merge(base, (shift_shape = :t,))),
             ("Skewed shifts", "right", merge(base, (shift_shape = :right,))),
             ("Skewed shifts", "left", merge(base, (shift_shape = :left,))),
             ("Trend", "δ = 5", merge(base, (δ = (k, K) -> 5.0,))),
             ("Trend", "δ = -5", merge(base, (δ = (k, K) -> -5.0,))),
             ("Opposing trends", "δ = ±5", merge(base, (δ = (k, K) -> isodd(k) ? 5.0 : -5.0,))),
             ("Correlated shifts", "ρ = 0.5", merge(base, (ρ = 0.5,))),
             ("Correlated shifts", "ρ = 0.9", merge(base, (ρ = 0.9,))),
             ("Mean reversion", "φ = 0.95", merge(base, (φ = 0.95,))),
             ("Mean reversion", "φ = 0.8", merge(base, (φ = 0.8,))),
             ("Regime switching", "q = 0.02", merge(base, (τ = (k, K) -> 0.0, Δ = 60.0, q = 0.02))),
             ("Regime switching", "q = 0.1", merge(base, (τ = (k, K) -> 0.0, Δ = 60.0, q = 0.1))),
             ("Seasonal", "P = 12", merge(base, (τ = (k, K) -> 0.0, A = 50.0, P = 12))),
             ("Seasonal", "P = 25", merge(base, (τ = (k, K) -> 0.0, A = 50.0, P = 25))),
             ("Skewed noise", "right", merge(base, (noise_shape = :right,))),
             ("Skewed noise", "left", merge(base, (noise_shape = :left,))),
             ("Heavy-tailed noise", "t3", merge(base, (noise_shape = :t,)))]



# One draw of a shape with mean 0 and variance 1 in every dimension.
function standard_draw(rng, shape, dimensions)

        if shape == :t; return rand(rng, TDist(3), dimensions) / sqrt(3); end
        if shape == :right; return randexp(rng, dimensions) .- 1; end
        if shape == :left; return 1 .- randexp(rng, dimensions); end

        return randn(rng, dimensions)
end

# Mode means, regimes and mixture-weight logits of the next period.
function next_period(rng, process, starts, means, regimes, logits)

        dimensions, K = length(starts[1]), length(starts)
        common_shift = standard_draw(rng, process.shift_shape, dimensions)
        means = copy(means)
        for k in 1:K
                shift = sqrt(process.ρ) * common_shift + sqrt(1 - process.ρ) * standard_draw(rng, process.shift_shape, dimensions)
                jump = (rand(rng) < process.p) * process.J * randn(rng, dimensions)
                means[k] = means[k] + (process.φ - 1) * (means[k] - starts[k]) .+ process.δ(k, K) + process.τ(k, K) * shift + jump

        end
        regimes = [rand(rng) < process.q ? 1 - regime : regime for regime in regimes]
        logits = logits + process.η * randn(rng, K)

        return means, regimes, logits
end

# Demand of period t given the mode means, regimes and mixture-weight logits.
function demand(rng, process, t, means, regimes, logits)

        K = length(means)
        cumulative_weights = cumsum(exp.(logits))
        k = findfirst(>=(rand(rng) * cumulative_weights[end]), cumulative_weights)
        offset = process.Δ * regimes[k] + process.A * sin(2π * (t / process.P + k / K))

        return means[k] .+ offset + process.σ(k, K) * standard_draw(rng, process.noise_shape, length(means[k]))
end
