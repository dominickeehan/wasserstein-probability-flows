# Effect of the order of smoothing's parameters on the middle rule, with the saved runs of equal-lists.jl. The old order was last week's price, shares from
# 0.001 up and equal weights. The right order goes from last week's price through falling shares to equal weights.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
for s in 1:3; counts = zeros(Int, 2, 3); println("cost ", [0.3, 0.5, 0.7][s])
        for f in readdir("temp/bidding/out/equal-lists")
                r = deserialize("temp/bidding/out/equal-lists/$f"); best = r.best[s][:, r.test]; equal = Float64.(r.profits[s][1][:, r.test, end]); A = r.profits[s][2]; n = size(A, 3); score(x) = 100 * sum(best .- x) / sum(best .- equal)
                old, new, wpf = tune(A, r.test), tune(A[:, :, [1; (n - 1):-1:2; n]], r.test), tune(r.profits[s][3], r.test); t(o) = (d = o .- wpf; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))))
                for (k, o) in enumerate((old, new)); v = t(o); counts[k, maximum(v) <= -2 ? 1 : minimum(v) >= 2 ? 3 : 2] += 1; end
                @printf("%-12s smoothing old order %.1f, right order %.1f, WPF11 %.1f | t %.1f %.1f, now %.1f %.1f\n", f[1:(end - 4)], score(old), score(new), score(wpf), t(old)..., t(new)...)
        end
        println("ahead / level / behind smoothing, old ", counts[1, :], " right ", counts[2, :])
end
