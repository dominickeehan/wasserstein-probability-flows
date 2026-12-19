using Serialization, Printf, Statistics
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
R = [deserialize("temp/bidding/out/woolworths-set-$k.jls") for k in 0:1]; println("products in both sets: ", length(intersect(R[1].thirty, R[2].thirty)))
for s in 1:3, (label, sets) in (("first 30", [1]), ("new 30", [2]), ("all 60", [1, 2]))
        pile(f) = reduce(vcat, [f(R[k]) for k in sets]); best, equal = pile(r -> r.best[s]), pile(r -> r.equal[s]); M = [pile(r -> r.tuned[s][m]) for m in 1:3]
        lost(x) = vec(sum(best .- x, dims = 2)); e = lost(equal); ok = e .> 1e-9; total(x) = 100 * sum(lost(x)) / sum(e); each(x) = 100 .* lost(x)[ok] ./ e[ok]
        println(@sprintf("cost %.1f %-8s | total: window %.1f smooth %.1f WPF11 %.1f | plain average over %d products: %.1f %.1f %.1f | median %.1f %.1f %.1f", [0.3, 0.5, 0.7][s], label, total.(M)..., sum(ok), mean.(each.(M))..., median.(each.(M))...))
        for (o, name) in ((2, "smooth"), (1, "window")); d = M[o] .- M[3]; p = vec(sum(d, dims = 2)); q = each(M[3]) .- each(M[o]); @printf("    WPF11 against %s: t weeks %.1f, t products %.1f, better %d worse %d | on the plain average %+.1f, t %.1f\n", name, newey_west(vec(sum(d, dims = 1))), mean(p) / (std(p) / sqrt(length(p))), count(<(-1e-9), p), count(>(1e-9), p), mean(q), mean(q) / (std(q) / sqrt(length(q)))); end
end
