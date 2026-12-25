# Less noisy comparison of WPF11, WPF22, smoothing and Kalman filter. Parameters are tuned on the first 50 orders and scored
# by the expected cost of the next 51 orders, so each repetition gives 51 test periods instead of one.
include("screen2-setup.jl")
function demands3(seed, x)
        rng = Xoshiro(seed); M = modes(x); d = x.dims; h = x.band
        e = randexp(rng, M); p = x.probs isa Tuple ? e ./ sum(e) : x.probs ./ sum(x.probs)
        centres = [1.0 * x.spacing * m for m in 1:M, _ in 1:d]
        means = centres .+ h .* (2 .* rand(rng, M, d) .- 1); signs = rand(rng, [-1.0, 1.0], M, d)
        demands = zeros(history_length, d); all_means = [means]; all_p = [p]
        for t in 1:history_length
                m = something(findfirst(>=(rand(rng)), cumsum(p)), M); demands[t, :] = means[m, :] + x.s * randn(rng, d)
                if x.kind == :steady; means = copy(means); for i in eachindex(means); abs(means[i] + x.ρ * signs[i] - centres[i]) > h && (signs[i] *= -1); means[i] += x.ρ * signs[i]; end
                elseif x.kind == :walk; means = fold.(means + x.ρ * randn(rng, M, d), centres, h)
                elseif x.kind == :jumps; hit = rand(rng, M) .< x.f; means = fold.(means + x.ρ / sqrt(x.f) * randn(rng, M, d) .* hit, centres, h)
                elseif x.kind == :redraw; hit = rand(rng, M) .< x.f; means = ifelse.(hit, centres .+ h .* (2 .* rand(rng, M, d) .- 1), means)   # new level anywhere in the range
                elseif x.kind == :swap; rand(rng) < x.f && (p = reverse(p)); end
                push!(all_means, means); push!(all_p, p)
        end
        demands, all_means, all_p
end
function screen3(seed, x, bs; nλ = 15)
        demands, M, P = demands3(seed, x); sorted = [stack([sortperm(demands[1:T, i]) for i in 1:x.dims]) for T in past_lengths]
        function score(Qs)
                map(bs) do b
                        tr = [sum(sum(loss(o, demands[past_lengths[ix] + 1, i], b) for (i, o) in enumerate(budget_order(Qs[ix, k], b, Inf))) for ix in 1:50) for k in axes(Qs, 2)]
                        tied = findall(<=(minimum(tr) * (1 + 1e-12)), tr); k = tied[(length(tied) + 1) ÷ 2]
                        mean(eloss(budget_order(Qs[ix, k], b, Inf), M[past_lengths[ix] + 1], x.s, b, P[past_lengths[ix] + 1]) for ix in 51:length(past_lengths))
                end
        end
        out = [[mean(eloss(budget_order(oracle_table(M[T + 1], x.s, P[T + 1]), b, Inf), M[T + 1], x.s, b, P[T + 1]) for T in past_lengths[51:5:end]) for b in bs],
               score(tables(demands, sorted, (ix, T, k) -> smoothing_weights(T, smoothing_parameters[k]), length(smoothing_parameters))), score(kalman_tables(demands))]
        λ1 = exp.(range(log(1e-3), log(1e1), length = nλ)) ./ x.dims .* (100 / x.spacing); λ2 = exp.(range(log(1e-5), log(1e1), length = nλ)) ./ x.dims
        for (D, λs) in ((WPF11_costs(demands), λ1), (WPF22_costs(demands), λ2))
                flows = [interior_point_WPF_rolling(D, λ, past_lengths) for λ in λs]
                push!(out, score(tables(demands, sorted, (ix, T, k) -> k == 1 ? windowing_weights(T, 1) : k == nλ + 2 ? ones(T) : max.(flows[k - 1][ix], 0), nλ + 2)))
        end
        stack(out)
end
