# From saved profits only. Constant λ tuned on the last x weeks without freezing anything, and how many of the last x weeks tell the λ values apart.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); r = deserialize("temp/bidding/out/price-grids/woolworths.jls"); J = r.test; xs = [8, 13, 26, 52]
for (name, q) in (("first 10", [1, 2, 4, 8, 14, 16, 18, 21, 22, 26]), ("other 10", [6, 11, 12, 13, 15, 19, 24, 25, 27, 29])), s in 1:3
        A = Float64.(r.profits[s][3][q, :, :]); best = r.best[s][q, J]; equal = Float64.(r.profits[s][1][q, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal)
        short(x) = [A[a, d, middle(vec(sum(view(A, a, max(1, d - x):(d - 1), :), dims = 1)))] for a in eachindex(q), d in J]; tells = [maximum(A[a, d, :]) - minimum(A[a, d, :]) > 1e-4 for a in eachindex(q), d in axes(A, 2)]
        @printf("%s cost %.1f constant λ %.1f | constant λ tuned on the last x weeks%s | weeks in which λ matters %.0f%%, so %.1f of 13\n", name, r.costs[s], score(tune(A, J)), join([@sprintf(" %d: %.1f", x, score(short(x))) for x in xs]), 100 * mean(tells), 13 * mean(tells))
end
