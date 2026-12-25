include("../train-and-test-newsvendor-setup.jl")
const underages = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 9.0]
const OFFSET = Ref(zeros(1, 1))
const DRIFT = Ref(zeros(1, 1))
const LABELS = Ref(Int[])
const qs = underages ./ (underages .+ 1)
# setting: (kind, dims, probs, spacing, s, ρ)
function scout_demands(seed, x)
        rng = Xoshiro(seed); M = length(x.probs); d = x.dims
        centres = x.kind == :shuffled ? stack([shuffle(rng, collect(1.0:M)) for _ in 1:d]) .* x.spacing : [1.0 * x.spacing * i for i in 1:M, _ in 1:d]
        if x.kind in (:box, :bounce, :reset); centres = x.spacing * rand(rng, M, d); end
        means = copy(centres)
        velocities = x.ρ * rand(rng, [-1.0, 1.0], M, d) .* (0.5 .+ rand(rng, M, d)); starts = copy(centres); OFFSET[] = 1.6 * x.spacing * rand(rng, M, d)
        directions = x.kind == :opposing ? [isodd(i) ? 1.0 : -1.0 for i in 1:M, _ in 1:d] : rand(rng, [-1.0, 1.0], M, d)
        demands = zeros(history_length, d); cum = cumsum(x.probs) ./ sum(x.probs)
        labels = zeros(Int, history_length)
        for t in 1:history_length
                m = something(findfirst(>=(rand(rng)), cum), M); labels[t] = m
                demands[t, :] = means[m, :] + x.s * randn(rng, d)
                if x.kind == :trend || x.kind == :opposing
                        means += x.ρ * directions
                elseif x.kind == :bounce   # constant speed, turning back at 0 and spacing
                        means = starts .+ t .* velocities
                        for i in eachindex(means); y = mod(means[i], 2x.spacing); means[i] = y > x.spacing ? 2x.spacing - y : y; end
                elseif x.kind == :reset   # each mode's level of each item is redrawn with chance ρ
                        hit = rand(rng, M, d) .< x.ρ; fresh = x.spacing * rand(rng, M, d)
                        means = ifelse.(hit, fresh, means)
                elseif x.kind == :sweep   # constant speed within 0.4 spacing of each centre
                        h = 0.4 * x.spacing; phase = (starts .- centres) .+ 0.0
                        for i in eachindex(means); y = mod(OFFSET[][i] + t * velocities[i], 4h); means[i] = centres[i] - h + (y > 2h ? 4h - y : y); end
                elseif x.kind == :rare   # the whole mode jumps with chance 0.02, with the variance per period of :walk
                        z = randn(rng, M, d); hit = rand(rng, M) .< 0.02; means += x.ρ * sqrt(50) * z .* hit
                elseif x.kind == :momentum   # shifts of standard deviation ρ that carry on with correlation 0.9
                        drift = t == 1 ? x.ρ * randn(rng, M, d) : 0.9 * DRIFT[] + sqrt(1 - 0.81) * x.ρ * randn(rng, M, d); DRIFT[] = drift; means += drift
                elseif x.kind == :season   # yearly cycle of 52 periods, a random phase for each mode and item, steepest shift ρ
                        phase = OFFSET[] ./ (1.6 * x.spacing) .* 2π; means = centres .+ x.ρ * 52 / 2π * (sin.(2π * t / 52 .+ phase))
                elseif x.kind == :common
                        means .+= x.ρ * randn(rng, 1, d)
                elseif x.kind == :rise
                        means .+= x.ρ
                elseif x.kind == :half   # half of the shift variance shared
                        means .+= x.ρ / sqrt(2) * randn(rng, 1, d); means += x.ρ / sqrt(2) * randn(rng, M, d)
                elseif x.kind == :own
                        z = randn(rng, M, d); means[m, :] += x.ρ * z[m, :]
                elseif x.kind == :jump
                        z = randn(rng, M, d); hit = rand(rng, M) .< 0.1; means += x.ρ * sqrt(10) * z .* hit
                else
                        means += x.ρ * randn(rng, M, d)
                end
                if x.kind == :box; for i in eachindex(means); y = mod(means[i], 2x.spacing); means[i] = y > x.spacing ? 2x.spacing - y : y; end; end
                if x.kind == :bounded   # each mode stays within 0.4 spacing of its centre
                        h = 0.4 * x.spacing
                        for i in eachindex(means)
                                y = mod(means[i] - centres[i] + h, 4h); means[i] = centres[i] - h + (y > 2h ? 4h - y : y)
                        end
                end
        end
        LABELS[] = labels
        demands, means
end
loss(o, w, b) = b * max(w - o, 0) + max(o - w, 0)
function eloss(orders, means, s, b, p)
        l = 0.0
        for i in axes(means, 2), m in axes(means, 1)
                z = (orders[i] - means[m, i]) / s; φ, Φ = pdf(Normal(), z), cdf(Normal(), z)
                l += p[m] * s * (b * (φ - z * (1 - Φ)) + φ + z * Φ)
        end
        l
end
function oracle(means, s, b, p)
        o = zeros(size(means, 2)); q = b / (b + 1)
        for i in eachindex(o)
                lo, hi = minimum(means[:, i]) - 10s, maximum(means[:, i]) + 10s
                for _ in 1:60; mid = (lo + hi) / 2; sum(p[m] * cdf(Normal(means[m, i], s), mid) for m in eachindex(p)) < q ? (lo = mid) : (hi = mid); end
                o[i] = (lo + hi) / 2
        end
        eloss(o, means, s, b, p)
end
function put_orders!(out, demands, sorted, w)   # out[i, b]
        tot = sum(w)
        for i in axes(sorted, 2)
                c = 0.0; b = 1
                for t in view(sorted, :, i)
                        c += w[t]
                        while b <= length(qs) && c >= (qs[b] - 1e-9) * tot; out[i, b] = demands[t, i]; b += 1; end
                        b > length(qs) && break
                end
        end
end
function weighted(demands, sorted, wf, n)
        O = zeros(size(demands, 2), length(qs), length(past_lengths), n)
        for k in 1:n, (ix, T) in enumerate(past_lengths); put_orders!(view(O, :, :, ix, k), demands, sorted[ix], wf(ix, T, k)); end
        O
end
function kalman(demands)
        O = zeros(size(demands, 2), length(qs), length(past_lengths), length(shift_ratios))
        for (k, r) in enumerate(shift_ratios), i in axes(demands, 2)
                l, P, se = demands[1, i], 1.0, 0.0
                for T in 2:history_length
                        e = demands[T, i] - l
                        if r == Inf; l = demands[T, i]; se += e^2; dv = sqrt(se / (T - 1))
                        else; V = P + r; se += e^2 / (V + 1); g = V / (V + 1); l += g * e; P = g; dv = sqrt(se / (T - 1) * (P + r + 1)); end
                        if T >= first(past_lengths); for b in eachindex(qs); O[i, b, T - first(past_lengths) + 1, k] = l + dv * quantile(Normal(), qs[b]); end; end
                end
        end
        O
end
function tuned(O, demands, next, x, p; shifts = nothing)
        out = zeros(length(qs)); par = zeros(length(qs)); d = size(demands, 2)
        for b in eachindex(qs)
                sh = shifts === nothing ? [0.0] : (underages[b] - 1) / (2sqrt(d * underages[b])) .* shifts
                n = size(O, 4); tr = zeros(n, length(sh))
                for (j, r) in enumerate(sh), k in 1:n, ix in 1:training_length, i in 1:d; tr[k, j] += loss(O[i, b, ix, k] + r, demands[past_lengths[ix] + 1, i], underages[b]); end
                v = vec(tr); tied = findall(<=(minimum(v) * (1 + 1e-12)), v); c = tied[(length(tied) + 1) ÷ 2]; k, j = Tuple(CartesianIndices(tr)[c])
                out[b] = eloss(O[:, b, end, k] .+ sh[j], next, x.s, underages[b], p); par[b] = k
        end
        out, par
end
const names = ["Oracle", "SAA", "Last", "Windowing", "Smoothing", "DLBA", "Kalman", "WPF11"]
function scout(seed, x; λs = exp.(range(log(1e-3), log(1e1), length = 13)) ./ x.dims .* (100 / x.spacing), wpf22 = false)
        demands, next = scout_demands(seed, x); p = x.probs ./ sum(x.probs)
        sorted = [stack([sortperm(demands[1:T, i]) for i in 1:x.dims]) for T in past_lengths]
        R = zeros(length(names), length(qs))
        R[1, :] = [oracle(next, x.s, b, p) for b in underages]
        R[2, :] = tuned(weighted(demands, sorted, (ix, T, k) -> ones(T), 1), demands, next, x, p)[1]
        R[3, :] = tuned(weighted(demands, sorted, (ix, T, k) -> windowing_weights(T, 1), 1), demands, next, x, p)[1]
        R[4, :] = tuned(weighted(demands, sorted, (ix, T, k) -> windowing_weights(T, window_sizes[k]), length(window_sizes)), demands, next, x, p)[1]
        R[5, :] = tuned(weighted(demands, sorted, (ix, T, k) -> smoothing_weights(T, smoothing_parameters[k]), length(smoothing_parameters)), demands, next, x, p)[1]
        R[6, :] = tuned(weighted(demands, sorted, (ix, T, k) -> DLBA_weight_table[ix, k], length(DLBA_ratios)), demands, next, x, p; shifts = DLBA_radii)[1]
        R[7, :] = tuned(kalman(demands), demands, next, x, p)[1]
        D = WPF11_costs(demands)
        flows = [interior_point_WPF_rolling(D, λ, past_lengths) for λ in λs]
        R[8, :], par = tuned(weighted(demands, sorted, (ix, T, k) -> k == 1 ? windowing_weights(T, 1) : k == length(λs) + 2 ? ones(T) : max.(flows[k - 1][ix], 0), length(λs) + 2), demands, next, x, p)
        R, par
end
