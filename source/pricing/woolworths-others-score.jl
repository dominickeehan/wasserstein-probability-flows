using Serialization, Printf, Statistics
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
function newey_west(d, lags = 4); e = d .- mean(d); n = length(d); v = sum(abs2, e) / n + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):n] .* e[1:(n - l)]) / n for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / n); end
r = deserialize("temp/bidding/out/woolworths-others.jls"); N, H, nw, ns = length(r.others), length(r.P[1]), length(r.windows), length(r.shares); test = (ceil(Int, 0.5 * r.W) + 2 - r.first_week):H
println(N, " products, ", length(test), " test weeks"); tens(a, n) = unique(round.(Int, range(a, a + n - 1, 10)))
for s in 1:3
        B = [r.base[i][d][1][k, s] for i in 1:N, d in 1:H, k in 1:(2 + nw + ns)]; Q = [r.P[i][d][k, s] for i in 1:N, d in 1:H, k in 1:20]; best = [r.base[i][d][2][s] for i in 1:N, d in 1:H]
        function tuned(A); past = [zeros(1, size(A, 3)); cumsum(dropdims(sum(A, dims = 1), dims = 1), dims = 1)]; pick = [last_best(past[d, :]) for d in test]; return reduce(hcat, [A[:, d, pick[a]] for (a, d) in enumerate(test)]), pick; end
        join3(a, b, c) = cat(a, b, c; dims = 3); lists = [("window", B[:, :, [1; 3:(2 + nw); 2]]), ("smooth", B[:, :, [1; (3 + nw):(2 + nw + ns); 2]]), ("WPF11", join3(B[:, :, 1:1], Q[:, :, 1:10], B[:, :, 2:2])), ("WPF22", join3(B[:, :, 1:1], Q[:, :, 11:20], B[:, :, 2:2])),
                 ("window 10", B[:, :, [1; 2 .+ unique(round.(Int, exp.(range(0, log(nw), 10)))); 2]]), ("smooth 10", B[:, :, [1; 2 .+ nw .+ tens(1, ns); 2]])]
        M = Dict(n => tuned(A) for (n, A) in lists); halves = (1:length(test), 1:div(length(test), 2), (div(length(test), 2) + 1):length(test))
        score(x, h = halves[1]) = 100 * (sum(best[:, test[h]]) - sum(x[:, h])) / (sum(best[:, test[h]]) - sum(B[:, test[h], 2]))
        hind(A) = minimum(100 * (sum(best[:, test]) - sum(A[:, test, k])) / (sum(best[:, test]) - sum(B[:, test, 2])) for k in axes(A, 3))
        println("\ncost ", [0.3, 0.5, 0.7][s], ", last week's price ", round(score(B[:, test, 1]), digits = 1))
        for (n, A) in lists; x, pick = M[n]; @printf("%-9s tuned %.1f | halves %.1f %.1f | hindsight %.1f | chosen %s\n", n, score(x), score(x, halves[2]), score(x, halves[3]), hind(A), string(sort(unique(pick)))); end
        for w in ("WPF11", "WPF22"), o in ("smooth", "window"); d = M[o][1] .- M[w][1]; p = vec(sum(d, dims = 2)); @printf("%s against %s: t over weeks %.1f, t over products %.1f, better on %d products, worse on %d\n", w, o, newey_west(vec(sum(d, dims = 1))), mean(p) / (std(p) / sqrt(N)), count(<(-1e-9), p), count(>(1e-9), p)); end
end
