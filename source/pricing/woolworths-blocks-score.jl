using Serialization, Printf, Statistics
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
function newey_west(d, lags = 4); e = d .- mean(d); n = length(d); v = sum(abs2, e) / n + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):n] .* e[1:(n - l)]) / n for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / n); end
for name in ("blocks of 1", "blocks of 3", "blocks of 10", "blocks of 30", "blocks of 90", "categories")
        file = "temp/bidding/out/woolworths-$name.jls"; isfile(file) || continue; r = deserialize(file); nb, nw, ns, n1, n2 = length(r.blocks), length(r.windows), length(r.shares), length(r.λ1), length(r.λ2)
        for s in 1:3
                B = reduce(hcat, [p[:, s] for p in r.base])'; b = [x[s] for x in r.clairvoyant]; Q = reduce(hcat, [sum(r.P[k][d][:, s] for k in 1:nb) for d in eachindex(b)])'
                test = (ceil(Int, 0.5 * r.W) + 2 - r.first_week):length(b); base = sum(b[test]) - sum(B[test, 2]); score(v) = 100 * (sum(b[test]) - sum(v)) / base
                path(M) = (past = [zeros(1, size(M, 2)); cumsum(M, dims = 1)]; [M[d, last_best(past[d, :])] for d in test])
                lists = [B[:, [1; 3:(2 + nw); 2]], B[:, [1; (3 + nw):(2 + nw + ns); 2]], [B[:, 1] Q[:, 1:n1] B[:, 2]], [B[:, 1] Q[:, (n1 + 1):(n1 + n2)] B[:, 2]]]
                paths = path.(lists); h = [minimum(score(M[test, k]) for k in axes(M, 2)) for M in lists]; k1 = argmin([score(Q[test, k]) for k in 1:n1]); k2 = argmin([score(Q[test, n1 + k]) for k in 1:n2])
                @printf("%-13s cost %.1f | tuned: window %.1f smooth %.1f WPF11 %.1f WPF22 %.1f | t against smooth: WPF11 %.1f WPF22 %.1f, against window: %.1f %.1f | hindsight %.1f %.1f %.1f %.1f at λ %.2g (%d of %d) and %.2g (%d of %d)\n", name, [0.3, 0.5, 0.7][s], score.(paths)..., newey_west(paths[2] .- paths[3]), newey_west(paths[2] .- paths[4]), newey_west(paths[1] .- paths[3]), newey_west(paths[1] .- paths[4]), h..., r.λ1[k1], k1, n1, r.λ2[k2], k2, n2)
        end
end
