# Separates freezing from short tuning. Constant λ tuned on all weeks, constant λ tuned on the last 13 weeks and the frozen-λ scheme with x = 13, from saved profits at the 14 supermarkets. Also repeats the 20 Woolworths products.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); chains = ["woolworths", "coles", "hofer", "sparSi", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "aeon", "watsons"]
for s in 1:3
        S = zeros(0, 4)
        for c in chains
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/lambda-fixed/$c.jls"); J = r.test; A = Float64.(r.profits[s][3]); best = r.best[s][:, J]; equal = Float64.(r.profits[s][1][:, J, end]); score(x, q = axes(A, 1)) = 100 * sum(best[q, :] .- x[q, :]) / sum(best[q, :] .- equal[q, :])
                short(x) = [A[a, d, middle(vec(sum(view(A, a, max(1, d - x):(d - 1), :), dims = 1)))] for a in axes(A, 1), d in J]; S = [S; score(tune(A, J)) score(short(13)) score(o.P[:, J, 1, s]) score(short(52))]
                c == "woolworths" && (q = [1, 2, 4, 8, 14, 16, 18, 21, 22, 26, 6, 11, 12, 13, 15, 19, 24, 25, 27, 29]; @printf("cost %.1f the 20 earlier Woolworths products x13 %.1f x8 %.1f\n", r.costs[s], score(o.P[:, J, 1, s], q), score(o.P[:, J, 2, s], q)))
        end
        m = mean(S, dims = 1); @printf("constant λ tuned on all weeks %.1f | constant λ tuned on last 13 weeks %.1f | on last 52 weeks %.1f | frozen, x = 13 %.1f (t over chains against last 13 weeks %.1f, lower at %d of 14)\n", m[1], m[2], m[4], m[3], (d = S[:, 3] .- S[:, 2]; mean(d) / (std(d) / sqrt(14))), count(S[:, 3] .< S[:, 2] .- 0.05))
end
