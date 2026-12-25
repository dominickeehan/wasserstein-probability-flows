# Removes one ingredient at a time from the steady-movement example. Tuned on the first 50 orders, scored by the expected cost
# of the next 51. stay is the chance that the next period keeps the current mode instead of drawing one from the weights.
# "fixed" methods have each mode's total weight set to its true share, which leaves only the weights within each mode.
include("screen2-setup.jl")
function demands6(seed, x)
        rng = Xoshiro(seed); M = modes(x); d = x.dims; h = x.band
        e = randexp(rng, M); p = x.probs isa Tuple ? e ./ sum(e) : x.probs ./ sum(x.probs)
        centres = [1.0 * x.spacing * m for m in 1:M, _ in 1:d]
        means = centres .+ h .* (2 .* rand(rng, M, d) .- 1); signs = rand(rng, [-1.0, 1.0], M, d)
        demands = zeros(history_length, d); all_means = [means]; labels = zeros(Int, history_length)
        for t in 1:history_length
                fresh = something(findfirst(>=(rand(rng)), cumsum(p)), M); keep = rand(rng) < x.stay
                m = t > 1 && keep ? labels[t - 1] : fresh; labels[t] = m
                demands[t, :] = means[m, :] + x.s * randn(rng, d); means = copy(means)
                # Each item (kind :item) or all items of a mode together (kind :mode) step by ρ / f with chance f, so the movement per period averages ρ.
                if x.kind == :turn        # moves by ρ every period and reverses with chance f, or when the move would leave the range. f = 0.5 is a random walk with steps ±ρ
                        for i in eachindex(means); rand(rng) < x.f && (signs[i] *= -1); abs(means[i] + x.ρ * signs[i] - centres[i]) > h && (signs[i] *= -1); means[i] += x.ρ * signs[i]; end
                elseif x.kind == :walk    # independent normal shifts with standard deviation ρ, reflected at the edge of the range
                        means = fold.(means + x.ρ * randn(rng, M, d), centres, h)
                end
                push!(all_means, means)
        end
        next_p(T) = [x.stay * (labels[T] == m) + (1 - x.stay) * p[m] for m in 1:M]
        demands, all_means, labels, p, next_p
end
function fix_shares(w, labels, p)
        w = copy(w)
        for m in eachindex(p)
                own = findall(==(m), view(labels, 1:length(w))); isempty(own) && continue; tot = sum(w[own])
                tot > 1e-9 ? (w[own] .*= p[m] / tot) : (w[own] .= 0; w[own[end]] = p[m])
        end
        w
end
function screen6(seed, x, bs; nλ = 13)
        demands, M, labels, p, next_p = demands6(seed, x); sorted = [stack([sortperm(demands[1:T, i]) for i in 1:x.dims]) for T in past_lengths]
        function score(Qs)
                map(bs) do b
                        tr = [sum(sum(loss(o, demands[past_lengths[ix] + 1, i], b) for (i, o) in enumerate(budget_order(Qs[ix, k], b, Inf))) for ix in 1:50) for k in axes(Qs, 2)]
                        tied = findall(<=(minimum(tr) * (1 + 1e-12)), tr); k = tied[(length(tied) + 1) ÷ 2]
                        mean(eloss(budget_order(Qs[ix, k], b, Inf), M[past_lengths[ix] + 1], x.s, b, next_p(past_lengths[ix])) for ix in 51:length(past_lengths))
                end
        end
        T_(wf, n) = score(tables(demands, sorted, wf, n))
        λ1 = exp.(range(log(1e-3), log(1e1), length = nλ)) ./ x.dims ./ 2; λ2 = exp.(range(log(1e-5), log(1e1), length = nλ)) ./ x.dims
        f1, f2 = [[interior_point_WPF_rolling(D, λ, past_lengths) for λ in λs] for (D, λs) in ((WPF11_costs(demands), λ1), (WPF22_costs(demands), λ2))]
        w_smooth(ix, T, k) = smoothing_weights(T, smoothing_parameters[k]); w_flow(f) = (ix, T, k) -> k == 1 ? windowing_weights(T, 1) : k == nλ + 2 ? ones(T) : max.(f[k - 1][ix], 0)
        fixed(wf) = (ix, T, k) -> fix_shares(wf(ix, T, k), labels, p)
        out = [[mean(eloss(budget_order(oracle_table(M[T + 1], x.s, next_p(T)), b, Inf), M[T + 1], x.s, b, next_p(T)) for T in past_lengths[51:end]) for b in bs],
               T_((ix, T, k) -> ones(T), 1), T_((ix, T, k) -> windowing_weights(T, 1), 1), T_((ix, T, k) -> windowing_weights(T, window_sizes[k]), length(window_sizes)),
               T_(w_smooth, length(smoothing_parameters)), score(kalman_tables(demands)), T_(w_flow(f1), nλ + 2), T_(w_flow(f2), nλ + 2),
               T_(fixed(w_smooth), length(smoothing_parameters)), T_(fixed(w_flow(f1)), nλ + 2), T_(fixed(w_flow(f2)), nλ + 2)]
        stack(out)
end
