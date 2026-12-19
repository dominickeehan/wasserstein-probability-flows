# From saved profits, no new solves. A constant λ each week, tuned on the profit of its own cost or of all three costs together, over the last y weeks or with past weeks fading with half-life h. Means over 18 supermarkets
# and t over supermarkets against the current tuning (own cost, all weeks).
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); chains = ["hofer", "sparSi", "galleria", "walmart", "tandt", "loblaws", "nofrills", "metro", "voila", "saveonfoods", "woolworths", "coles", "aeon", "watsons", "spar", "parknshop", "billa", "jasons"]
data = [deserialize("temp/bidding/out/price-grids/$c.jls") for c in chains]; rules = [("last", 13), ("last", 26), ("last", 52), ("fade", 13), ("fade", 26), ("fade", 52), ("last", 10000)]
weight(rule, d) = rule[1] == "last" ? [e >= d - rule[2] ? 1.0 : 0.0 for e in 1:(d - 1)] : [0.5^((d - 1 - e) / rule[2]) for e in 1:(d - 1)]
for (title, m) in (("WPF11", 3), ("smoothing", 2), ("windowing", 1)), s in 1:3
        S = zeros(length(chains), length(rules), 2)
        for (i, r) in enumerate(data)
                J = r.test; A = Float64.(r.profits[s][m]); Q = sum(Float64.(r.profits[k][m]) for k in 1:3); best = r.best[s][:, J]; equal = Float64.(r.profits[s][1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal)
                for (j, rule) in enumerate(rules); W = [weight(rule, d) for d in J]; for (l, E) in enumerate((A, Q)); S[i, j, l] = score([A[a, d, middle(vec(W[h]' * view(E, a, 1:(d - 1), :)))] for a in axes(A, 1), (h, d) in enumerate(J)]); end; end
        end
        base = S[:, end, 1]; for (l, n) in enumerate(("own cost   ", "three costs")); println(rpad(title, 10), [0.3, 0.5, 0.7][s], " ", n, join([(d = S[:, j, l] .- base; @sprintf(" %s%s %.1f (%.1f, %d)", rule[1], rule[2] == 10000 ? " all" : " $(rule[2])", mean(S[:, j, l]), all(abs.(d) .< 1e-6) ? 0.0 : mean(d) / (std(d) / sqrt(18)), count(d .< -0.05))) for (j, rule) in enumerate(rules)], " |")); end
end
