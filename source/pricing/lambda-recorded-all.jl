# Recorded profits of the frozen-λ scheme on all 20 Woolworths products together, against constant λ and against constant λ tuned on the same x weeks. x itself is tuned in the same way for both (1000 is all weeks).
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); r = deserialize("temp/bidding/out/price-grids/woolworths.jls"); J = r.test; H = size(r.best[1], 2); xs = [8, 13, 26, 52, 1000]
sets = ([1, 2, 4, 8, 14, 16, 18, 21, 22, 26], [6, 11, 12, 13, 15, 19, 24, 25, 27, 29]); R = reduce(vcat, deserialize("temp/bidding/out/lambda-rules/woolworths-recorded-$(hash((q, xs))).jls").R for q in sets); q = reduce(vcat, sets)
for s in 1:3
        B = [Float64.(x[q, :, :]) for x in r.profits[s]]; A = B[3]; best = r.best[s][q, J]; equal = B[1][:, J, end]; score(x) = 100 * sum(best .- x) / sum(best .- equal); c = tune(A, J)
        F = stack([permutedims(z[1][:, :, s]) for z in R]; dims = 1); S = [A[a, d, middle(vec(sum(view(A, a, max(1, d - x):(d - 1), :), dims = 1)))] for a in eachindex(q), d in 1:H, x in xs]
        test(x, y) = (d = y .- x; @sprintf("t %.1f %.1f", newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))))
        f, g = tune(F, J), tune(S, J); ahead = count(a -> sum(f[a, :]) > sum(c[a, :]) + 1e-4, eachindex(q)); behind = count(a -> sum(f[a, :]) < sum(c[a, :]) - 1e-4, eachindex(q)); half = length(J) ÷ 2; part(x, h) = 100 * sum(best[:, h] .- x[:, h]) / sum(best[:, h] .- equal[:, h])
        @printf("cost %.1f | window %.1f smooth %.1f constant λ %.1f | frozen%s | same tuning, not frozen%s | x tuned frozen %.1f (against constant %s, products better %d worse %d, halves %.1f to %.1f and %.1f to %.1f), not frozen %.1f (against constant %s), frozen against not frozen %s\n", r.costs[s], score(tune(B[1], J)), score(tune(B[2], J)), score(c),
                join([@sprintf(" %d: %.1f", xs[i], score(F[:, J, i])) for i in 1:4]), join([@sprintf(" %d: %.1f", xs[i], score(S[:, J, i])) for i in 1:4]), score(f), test(f, c) |> t -> t, ahead, behind, part(c, 1:half), part(f, 1:half), part(c, (half + 1):length(J)), part(f, (half + 1):length(J)), score(g), test(g, c), test(f, g))
end
