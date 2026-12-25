# Fast screen without WPF solves. "Tracker" knows which mode every past demand came from, gives each mode its past share of
# demands and smooths within each mode (tuned like the others). It shows the room there is for a method that follows modes.
include("scout-setup.jl")
const levels = collect(0.01:0.01:0.99)
function level_table!(out, demands, sorted, w)   # out[i, ℓ]
        tot = sum(w)
        for i in axes(sorted, 2)
                c = 0.0; b = 1
                for t in view(sorted, :, i)
                        c += w[t]
                        while b <= 99 && c >= (levels[b] - 1e-9) * tot; out[i, b] = demands[t, i]; b += 1; end
                        b > 99 && break
                end
                while b <= 99; out[i, b] = demands[sorted[end, i], i]; b += 1; end
        end
end
# Orders at underage cost b under a budget B on the sum of the orders.
function budget_order(Q, b, B)
        ℓ = round(Int, 100b / (b + 1)); s = sum(view(Q, :, ℓ))
        if s <= B; return Q[:, ℓ]; end
        while ℓ > 1 && sum(view(Q, :, ℓ - 1)) > B; ℓ -= 1; end
        if ℓ == 1; return Q[:, 1] .* (B / max(sum(Q[:, 1]), 1e-9)); end
        lo, hi = view(Q, :, ℓ - 1), view(Q, :, ℓ); θ = (B - sum(lo)) / (sum(hi) - sum(lo))
        lo .+ θ .* (hi .- lo)
end
function oracle_table(next, s, p)
        Q = zeros(size(next, 2), 99)
        for i in axes(Q, 1), ℓ in 1:99
                lo, hi = minimum(next[:, i]) - 6s, maximum(next[:, i]) + 6s
                for _ in 1:40; mid = (lo + hi) / 2; sum(p[m] * cdf(Normal(next[m, i], s), mid) for m in eachindex(p)) < levels[ℓ] ? (lo = mid) : (hi = mid); end
                Q[i, ℓ] = (lo + hi) / 2
        end
        Q
end
# Labels are recomputed with the same draws.
tables(demands, sorted, wf, n) = [(Q = zeros(size(demands, 2), 99); level_table!(Q, demands, sorted[ix], wf(ix, T, k)); Q) for (ix, T) in enumerate(past_lengths), k in 1:n]
function tuned_costs(Qs, demands, next, x, p, problems)
        map(problems) do (b, B)
                n = size(Qs, 2); tr = zeros(n)
                for k in 1:n, ix in 1:training_length; o = budget_order(Qs[ix, k], b, B); for i in eachindex(o); tr[k] += loss(o[i], demands[past_lengths[ix] + 1, i], b); end; end
                tied = findall(<=(minimum(tr) * (1 + 1e-12)), tr); k = tied[(length(tied) + 1) ÷ 2]
                eloss(budget_order(Qs[end, k], b, B), next, x.s, b, p)
        end
end
# DLBA with its radius, which raises every order by (b - 1) r / (2 sqrt(d b)).
function full_DLBA(Qs, demands, next, x, p, problems)
        map(problems) do (b, B)
                shifts = b == 1 ? [0.0] : (b - 1) / (2sqrt(x.dims * b)) .* DLBA_radii; n = size(Qs, 2); tr = zeros(n, length(shifts)); ℓ = round(Int, 100b / (b + 1))
                for (j, r) in enumerate(shifts), k in 1:n, ix in 1:training_length, i in 1:x.dims; tr[k, j] += loss(Qs[ix, k][i, ℓ] + r, demands[past_lengths[ix] + 1, i], b); end
                v = vec(tr); tied = findall(<=(minimum(v) * (1 + 1e-12)), v); k, j = Tuple(CartesianIndices(tr)[tied[(length(tied) + 1) ÷ 2]])
                eloss(Qs[end, k][:, ℓ] .+ shifts[j], next, x.s, b, p)
        end
end
function kalman_tables(demands)
        Qs = [zeros(size(demands, 2), 99) for _ in past_lengths, _ in shift_ratios]; z = quantile.(Normal(), levels)
        for (k, r) in enumerate(shift_ratios), i in axes(demands, 2)
                l, P, se = demands[1, i], 1.0, 0.0
                for T in 2:history_length
                        e = demands[T, i] - l
                        if r == Inf; l = demands[T, i]; se += e^2; dv = sqrt(se / (T - 1))
                        else; V = P + r; se += e^2 / (V + 1); g = V / (V + 1); l += g * e; P = g; dv = sqrt(se / (T - 1) * (P + r + 1)); end
                        if T >= first(past_lengths); Qs[T - first(past_lengths) + 1, k][i, :] .= l .+ dv .* z; end
                end
        end
        Qs
end
const αs = [0.0; logrange30(1e-3, 1)]
function tracker_weights(labels, T, α)
        w = zeros(T); M = maximum(labels); seen = zeros(Int, M)
        for t in T:-1:1; m = labels[t]; w[t] = α == 1 ? (seen[m] == 0 ? 1.0 : 0.0) : (1 - α)^seen[m]; seen[m] += 1; end
        tot = zeros(M); for t in 1:T; tot[labels[t]] += w[t]; end
        for t in 1:T; w[t] *= seen[labels[t]] / tot[labels[t]]; end
        w
end
function screen(seed, x, problems; wpf = false, λs = exp.(range(log(1e-3), log(1e1), length = parse(Int, get(ENV, "NL", "13")))) ./ x.dims .* (100 / x.spacing))
        demands, next = scout_demands(seed, x); labels = LABELS[]; p = x.probs ./ sum(x.probs)
        sorted = [stack([sortperm(demands[1:T, i]) for i in 1:x.dims]) for T in past_lengths]
        OQ = oracle_table(next, x.s, p)
        run(wf, n) = tuned_costs(tables(demands, sorted, wf, n), demands, next, x, p, problems)
        out = [[eloss(budget_order(OQ, b, B), next, x.s, b, p) for (b, B) in problems],
               run((ix, T, k) -> ones(T), 1), run((ix, T, k) -> windowing_weights(T, 1), 1),
               run((ix, T, k) -> windowing_weights(T, window_sizes[k]), length(window_sizes)),
               run((ix, T, k) -> smoothing_weights(T, smoothing_parameters[k]), length(smoothing_parameters)),
               full_DLBA(tables(demands, sorted, (ix, T, k) -> DLBA_weight_table[ix, k], length(DLBA_ratios)), demands, next, x, p, problems),
               tuned_costs(kalman_tables(demands), demands, next, x, p, problems),
               run((ix, T, k) -> tracker_weights(labels, T, αs[k]), length(αs))]
        if wpf
                D = WPF11_costs(demands); flows = [interior_point_WPF_rolling(D, λ, past_lengths) for λ in λs]
                push!(out, run((ix, T, k) -> k == 1 ? windowing_weights(T, 1) : k == length(λs) + 2 ? ones(T) : max.(flows[k - 1][ix], 0), length(λs) + 2))
        end
        if wpf && haskey(ENV, "BOTH")
                λ2 = exp.(range(log(1e-4), log(1e1), length = length(λs))) ./ x.dims
                D = WPF22_costs(demands); flows2 = [interior_point_WPF_rolling(D, λ, past_lengths) for λ in λ2]
                push!(out, run((ix, T, k) -> k == 1 ? windowing_weights(T, 1) : k == length(λs) + 2 ? ones(T) : max.(flows2[k - 1][ix], 0), length(λs) + 2))
        end
        stack(out)   # problem × method
end
