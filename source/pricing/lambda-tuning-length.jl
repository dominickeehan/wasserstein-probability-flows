# From saved profits of the constant λ at 14 supermarkets, no new solves. λ is tuned on the last y weeks, from each product's own profit or from the profit of all 30 products together (each over its typical price).
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); chains = ["woolworths", "coles", "hofer", "sparSi", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "aeon", "watsons"]; ys = [13, 26, 52, 78, 1000]
for (title, m) in (("WPF11", 3), ("smoothing", 2)), s in 1:3
        own, all = zeros(length(chains), length(ys)), zeros(length(chains), length(ys))
        for (i, c) in enumerate(chains)
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); J = r.test; A = Float64.(r.profits[s][m]); best = r.best[s][:, J]; equal = Float64.(r.profits[s][1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); Q = dropdims(sum(A ./ r.typical[axes(A, 1)], dims = 1), dims = 1)
                for (j, y) in enumerate(ys); own[i, j] = score([A[a, d, middle(vec(sum(view(A, a, max(1, d - y):(d - 1), :), dims = 1)))] for a in axes(A, 1), d in J]); all[i, j] = score([A[a, d, middle(vec(sum(view(Q, max(1, d - y):(d - 1), :), dims = 1)))] for a in axes(A, 1), d in J]); end
        end
        t(x) = (d = x .- own[:, end]; mean(d) / (std(d) / sqrt(length(d)))); show(M) = join([@sprintf(" %s: %.1f (t %.1f, lower at %d)", y == 1000 ? "all" : y, mean(M[:, j]), t(M[:, j]), count(M[:, j] .< own[:, end] .- 0.05)) for (j, y) in enumerate(ys)], ",")
        println(title, " cost ", [0.3, 0.5, 0.7][s], " | own profit", show(own), " | all products together", show(all))
end
