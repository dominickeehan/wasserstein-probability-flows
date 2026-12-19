# Old grids (equal-lists.jl, smoothing in the right order) against the new ones (price-grids.jl) on the same 30 products, from saved profits.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); hk = ("aeon", "watsons", "jasons", "parknshop")
for s in 1:3
        D = zeros(0, 3); G = Tuple{String, Float64, Float64}[]; tally = zeros(Int, 2, 3)
        for f in readdir("temp/bidding/out/price-grids")
                c = f[1:(end - 4)]; r = deserialize("temp/bidding/out/price-grids/$f"); o = deserialize("temp/bidding/out/equal-lists/$f"); N = length(r.thirty); o.thirty[1:N] == r.thirty && o.test == r.test || error(c)
                best = r.best[s][:, r.test]; equal = Float64.(r.profits[s][1][:, r.test, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); new = tune.(r.profits[s], Ref(r.test)); A = o.profits[s][2][1:N, :, :]; n = size(A, 3)
                old = (tune(o.profits[s][1][1:N, :, :], r.test), tune(A[:, :, [1; (n - 1):-1:2; n]], r.test), tune(o.profits[s][3][1:N, :, :], r.test)); D = [D; [score(new[k]) - score(old[k]) for k in 1:3]']; push!(G, (c, score(new[3]) - score(new[2]), score(new[3]) - score(new[1])))
                for (k, M) in enumerate((old, new)); d = M[2] .- M[3]; v = (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); tally[k, maximum(v) <= -2 ? 1 : minimum(v) >= 2 ? 3 : 2] += 1; end
        end
        m(k, z) = mean(g[k] for g in G if (g[1] in hk) == z); t(v) = mean(v) / (std(v) / sqrt(length(v)))
        @printf("cost %.1f new minus old: windowing %.2f smoothing %.2f WPF11 %.2f, largest WPF11 %.1f | counts against smoothing old %s new %s | WPF11 minus smoothing Hong Kong %.2f, others %.2f, all t %.1f | minus windowing Hong Kong %.2f, others %.2f, all t %.1f\n", [0.3, 0.5, 0.7][s], mean(D, dims = 1)..., maximum(abs, D[:, 3]), tally[1, :], tally[2, :], m(2, true), m(2, false), t([g[2] for g in G]), m(3, true), m(3, false), t([g[3] for g in G]))
end
