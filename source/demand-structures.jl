# Mixtures with richer mode structure for sweep-ex-post-demand-structures-newsvendor.jl, and the
# functions that simulate them.



# Each mode k has a start, a noise factor L[k] and a shift factor S[k]. Demand from mode k is its
# mean plus L[k] times a standard normal draw, so its covariance is L[k] L[k]ᵀ, and each period its
# mean moves by S[k] times another. The base structure is that of the Table 2 and Table 3 scripts,
# where mode k starts at 100k in every dimension with L[k] = 20I and S[k] = 15I and the modes are
# equally likely. The drift and ring fields change the shapes of the modes and do nothing at these
# values. The speed scales every change of the modes from one period to the next, so the mixture is
# stationary at speed 0 and as in the Table 2 script at speed 1.
base =(starts = (rng, K, d) -> [fill(100.0 * k, d) for k in 1:K],
        noise = (rng, k, K, d) -> 20.0 * I(d),          # Noise factor L[k].
        shifts = (rng, k, K, d) -> 15.0 * I(d),         # Shift factor S[k].
        weights = (rng, K) -> fill(1 / K, K),           # Mode probabilities.
        width_drift = 0.0,                              # Standard deviation of each period's change of each mode's log width.
        shape_drift = 0.0,                              # Standard deviation of each period's change of each entry of L[k].
        ring_radius = 0.0,                              # Radius of ring-shaped modes.
        speed = 1.0)                                    # Factor on every change of the modes.

# Correlation matrix with every pair of dimensions correlated ρ.
equicorrelation(ρ, d) = (1 - ρ) * I(d) + ρ * ones(d, d)

# Uniformly random rotation of d dimensions from the QR decomposition of a Gaussian matrix (arXiv:math-ph/0609050).
function random_rotation(rng, d)

        F = qr(randn(rng, d, d))

        return Matrix(F.Q) * Diagonal(sign.(diag(F.R)))
end

# Axis lengths spread geometrically from 1/r to r over d dimensions, and factors spread the same way
# over modes.
geometric_spread(r, n) = n == 1 ? ones(1) : r .^ (2 .* (0:(n - 1)) ./ (n - 1) .- 1)

# Starts of the base structure with the order of the modes shuffled separately in each dimension.
# The modes no longer lie on the diagonal but each dimension's starts are as in the base.
function permuted_starts(rng, K, d)

        orders = [randperm(rng, K) for _ in 1:d]

        return [[100.0 * orders[i][k] for i in 1:d] for k in 1:K]
end

# Starts drawn uniformly from the box that holds the base starts.
random_starts(rng, K, d) = [100 .+ 100 * (K - 1) * rand(rng, d) for _ in 1:K]

# Mixtures of the same structure as the base but with correlated, elongated, wider or narrower,
# ring-shaped or changing modes, other layouts of the mode starts and other directions of the
# shifts. Elongated modes have axes from 20/3 to 60 long. Random choices are made afresh for each repetition.
structures = [("Base", "", base),
              ("Correlated modes", "ρ = 0.5", merge(base, (noise = (rng, k, K, d) -> 20 * cholesky(equicorrelation(0.5, d)).L,))),
              ("Correlated modes", "ρ = 0.9", merge(base, (noise = (rng, k, K, d) -> 20 * cholesky(equicorrelation(0.9, d)).L,))),
              ("Elongated modes", "aligned", merge(base, (noise = (rng, k, K, d) -> 20 * Diagonal(geometric_spread(3, d)),))),
              ("Elongated modes", "rotated", merge(base, (noise = (rng, k, K, d) -> 20 * random_rotation(rng, d) * Diagonal(geometric_spread(3, d)),))),
              ("Mode widths", "random", merge(base, (noise = (rng, k, K, d) -> 20 * 3^(2 * rand(rng) - 1) * I(d),))),
              ("Nested modes", "", merge(base, (starts = (rng, K, d) -> [fill(100.0, d) for k in 1:K], noise = (rng, k, K, d) -> 20 * geometric_spread(3, K)[k] * I(d)))),
              ("Mode spacing", "30", merge(base, (starts = (rng, K, d) -> [fill(100.0 + 30 * (k - 1), d) for k in 1:K],))),
              ("Mode spacing", "300", merge(base, (starts = (rng, K, d) -> [fill(100.0 + 300 * (k - 1), d) for k in 1:K],))),
              ("Paired modes", "", merge(base, (starts = (rng, K, d) -> [fill(100.0 + 300 * div(k - 1, 2) + 40 * mod(k - 1, 2), d) for k in 1:K],))),
              ("Permuted layout", "", merge(base, (starts = permuted_starts,))),
              ("Random layout", "", merge(base, (starts = random_starts,))),
              ("Diagonal shifts", "ρ = 0.9", merge(base, (shifts = (rng, k, K, d) -> 15 * cholesky(equicorrelation(0.9, d)).L,))),
              ("One-direction shifts", "", merge(base, (shifts = (rng, k, K, d) -> 15 * sqrt(d) * normalize(randn(rng, d)) * [1; zeros(d - 1)]',))),
              ("Changing widths", "", merge(base, (width_drift = 0.1,))),
              ("Changing shapes", "", merge(base, (shape_drift = 1.0,))),
              ("Ring-shaped modes", "", merge(base, (noise = (rng, k, K, d) -> 5.0 * I(d), ring_radius = 40.0))),
              ("Rich mixture", "", merge(base, (starts = random_starts,
                                                noise = (rng, k, K, d) -> 20 * 3^(2 * rand(rng) - 1) * random_rotation(rng, d) * Diagonal(geometric_spread(3, d)),
                                                weights = (rng, K) -> normalize(randexp(rng, K), 1))))]



# Starts, noise factors, shift factors and probabilities of the modes of one repetition.
function layout(rng, structure, K, dimensions)

        starts = structure.starts(rng, K, dimensions)
        noise_factors = [Matrix{Float64}(structure.noise(rng, k, K, dimensions)) for k in 1:K]
        shift_factors = [Matrix{Float64}(structure.shifts(rng, k, K, dimensions)) for k in 1:K]

        return starts, noise_factors, shift_factors, structure.weights(rng, K)
end

# Mode means and noise factors of the next period. Means move by speed times S[k] times a standard
# normal draw. Widths change by a factor exp(speed * width_drift * z) and shapes by
# speed * shape_drift times a standard normal matrix.
function next_period(rng, structure, means, noise_factors, shift_factors)

        means = [means[k] + structure.speed * (shift_factors[k] * randn(rng, length(means[k]))) for k in eachindex(means)]
        if structure.width_drift > 0; noise_factors = [exp(structure.speed * structure.width_drift * randn(rng)) * L for L in noise_factors]; end
        if structure.shape_drift > 0; noise_factors = [L + structure.speed * structure.shape_drift * randn(rng, size(L)) for L in noise_factors]; end

        return means, noise_factors
end

# Demand from a mode chosen with the mode probabilities. A ring-shaped mode adds ring_radius in a
# uniformly random direction.
function demand(rng, structure, means, noise_factors, weights)

        cumulative_weights = cumsum(weights)
        k = findfirst(>=(rand(rng) * cumulative_weights[end]), cumulative_weights)
        dimensions = length(means[k])
        ring = structure.ring_radius > 0 ? structure.ring_radius * normalize(randn(rng, dimensions)) : zeros(dimensions)

        return means[k] + ring + noise_factors[k] * randn(rng, dimensions)
end
