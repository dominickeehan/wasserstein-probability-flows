# Demand processes with a range around each centre. x = (; kind, dims, probs, spacing, s, ρ, band, f).
# probs is a vector, or (:random, n) for n weights drawn uniformly from the simplex in each repetition.
include("screen-setup.jl")
fold(y, c, h) = h == Inf ? y : (z = mod(y - c + h, 4h); c - h + (z > 2h ? 4h - z : z))
modes(x) = x.probs isa Tuple ? x.probs[2] : length(x.probs)
function demands2(seed, x)
        rng = Xoshiro(seed); M = modes(x); d = x.dims; h = x.band
        e = randexp(rng, M); p = x.probs isa Tuple ? e ./ sum(e) : x.probs ./ sum(x.probs)
        centres = [1.0 * x.spacing * m for m in 1:M, _ in 1:d]
        means = centres .+ (h == Inf ? 0.0 : h) .* (2 .* rand(rng, M, d) .- 1); signs = rand(rng, [-1.0, 1.0], M, d)
        demands = zeros(history_length, d); labels = zeros(Int, history_length); up = -1.0
        for t in 1:history_length
                m = something(findfirst(>=(rand(rng)), cumsum(p)), M); labels[t] = m
                demands[t, :] = means[m, :] + x.s * randn(rng, d)
                if x.kind == :steady          # moves by ρ, reversing when the move would leave the range
                        for i in eachindex(means); abs(means[i] + x.ρ * signs[i] - centres[i]) > h && (signs[i] *= -1); means[i] += x.ρ * signs[i]; end
                elseif x.kind == :walk        # independent normal shifts, reflected at the edge of the range
                        means = fold.(means + x.ρ * randn(rng, M, d), centres, h)
                elseif x.kind == :jumps       # each mode shifts with chance f, with the same variance per period
                        hit = rand(rng, M) .< x.f; means = fold.(means + x.ρ / sqrt(x.f) * randn(rng, M, d) .* hit, centres, h)
                elseif x.kind == :oneitem     # one item of each mode shifts per period, with the same total variance
                        for m in 1:M; i = rand(rng, 1:d); means[m, i] = fold(means[m, i] + x.ρ * sqrt(d) * randn(rng), centres[m, i], h); end
                elseif x.kind == :swap        # means stay, mode probabilities are reversed with chance f
                        rand(rng) < x.f && (p = reverse(p))
                elseif x.kind == :shares      # means stay, the first mode's probability moves by f and turns back at 0.1 and 0.9
                        q = p[1]; (q + up * x.f < 0.1 - 1e-9 || q + up * x.f > 0.9 + 1e-9) && (up = -up); p = [q + up * x.f, 1 - q - up * x.f]
                end
        end
        demands, means, labels, p
end
function screen2(seed, x, problems; nλ = parse(Int, get(ENV, "NL", "13")))
        demands, next, labels, p = demands2(seed, x)
        sorted = [stack([sortperm(demands[1:T, i]) for i in 1:x.dims]) for T in past_lengths]; OQ = oracle_table(next, x.s, p)
        run(wf, n) = tuned_costs(tables(demands, sorted, wf, n), demands, next, x, p, problems)
        λ1 = exp.(range(log(1e-3), log(1e1), length = nλ)) ./ x.dims .* (100 / x.spacing); λ2 = exp.(range(log(1e-4), log(1e1), length = nλ)) ./ x.dims
        out = [[eloss(budget_order(OQ, b, B), next, x.s, b, p) for (b, B) in problems],
               run((ix, T, k) -> ones(T), 1), run((ix, T, k) -> windowing_weights(T, 1), 1),
               run((ix, T, k) -> windowing_weights(T, window_sizes[k]), length(window_sizes)),
               run((ix, T, k) -> smoothing_weights(T, smoothing_parameters[k]), length(smoothing_parameters)),
               full_DLBA(tables(demands, sorted, (ix, T, k) -> DLBA_weight_table[ix, k], length(DLBA_ratios)), demands, next, x, p, problems),
               tuned_costs(kalman_tables(demands), demands, next, x, p, problems)]
        for (D, λs) in ((WPF11_costs(demands), λ1), (WPF22_costs(demands), λ2))
                flows = [interior_point_WPF_rolling(D, λ, past_lengths) for λ in λs]
                push!(out, run((ix, T, k) -> k == 1 ? windowing_weights(T, 1) : k == nλ + 2 ? ones(T) : max.(flows[k - 1][ix], 0), nλ + 2))
        end
        stack(out)   # problem × (oracle, SAA, last, window, smoothing, DLBA, Kalman, WPF11, WPF22)
end
