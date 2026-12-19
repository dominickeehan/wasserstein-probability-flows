# From saved profits of the constant λ, no new solves. λ is tuned on the last x weeks (or with past weeks fading with half-life x) and x is chosen each week by past profit, either for each product or once for all products of a supermarket.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); quick = ["hofer", "sparSi", "galleria", "walmart", "tandt", "loblaws", "nofrills", "metro", "voila", "saveonfoods"]; slow = ["woolworths", "coles", "watsons", "aeon", "spar", "parknshop", "billa", "jasons"]
old(c, s, m) = (r = deserialize("temp/bidding/out/price-grids/$c.jls"); (r.test, r.best[s], Float64.(r.profits[s][m]), Float64.(r.profits[s][1][:, :, end]), r.typical)); new(c, s, m) = (o = deserialize("temp/bidding/out/lambda-fresh/$c.jls"); (o.test, o.best[:, :, s], Float64.(o.P[m][:, :, :, s]), Float64.(o.P[1][:, :, end, s]), o.typical))
xs = [13, 26, 52, 10000]; largest(u) = findlast(>=(maximum(u) - 1e-9), u)
for m in (3, 2), (name, list, f) in (("10 fast, first 30", quick, old), ("8 others", slow, old), ("700 new products", quick, new)), s in 1:3
        S = zeros(length(list), 7)
        for (i, c) in enumerate(list)
                J, best, A, equal, typical = f(c, s, m); N, H, _ = size(A); score(x) = 100 * sum(best[:, J] .- x) / sum(best[:, J] .- equal[:, J]); streams = [zeros(N, H, 4) for _ in 1:2]
                for (l, kind) in enumerate(("last", "fade")), (j, x) in enumerate(xs), d in 1:H; w = [kind == "last" ? Float64(e >= d - x) : 0.5^((d - 1 - e) / x) for e in 1:(d - 1)]; for a in 1:N; streams[l][a, d, j] = A[a, d, middle(d == 1 ? zeros(size(A, 3)) : vec(w' * view(A, a, 1:(d - 1), :)))]; end; end
                S[i, 1] = score(streams[1][:, J, 4]); S[i, 2] = score(streams[2][:, J, 3])
                for l in 1:2; Q = streams[l]; past = cumsum(Q, dims = 2); S[i, 1 + 2l] = score([Q[a, d, largest(past[a, d - 1, :])] for a in 1:N, d in J]); all = dropdims(sum(past ./ typical, dims = 1), dims = 1); S[i, 2 + 2l] = score([Q[a, d, largest(all[d - 1, :])] for a in 1:N, d in J]); end
                S[i, 7] = minimum(score(streams[l][:, J, j]) for l in 1:2, j in 1:4)
        end
        d(j) = (e = S[:, j] .- S[:, 1]; @sprintf("%.1f (%+.2f, t %.1f, lower %d higher %d)", mean(S[:, j]), mean(e), all(abs.(e) .< 1e-9) ? 0.0 : mean(e) / (std(e) / sqrt(length(e))), count(e .< -0.05), count(e .> 0.05)))
        println(m == 3 ? "WPF11 " : "smoothing ", name, " cost ", [0.3, 0.5, 0.7][s], @sprintf(": all weeks %.1f", mean(S[:, 1])), " | half-life a year ", d(2), " | last x, per product ", d(3), ", per supermarket ", d(4), " | half-life x, per product ", d(5), ", per supermarket ", d(6))
end
