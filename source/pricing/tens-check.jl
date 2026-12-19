using Serialization, Printf, Statistics
# Ten values plus the last price only and equal weights, for two smoothing ranges, and the splits
# 25/25/50 and 33/33/33. Scores have equal weights on every earlier price = 100.
last_best(v) = findlast(>=(maximum(v) - 1e-9), v); out = "temp/bidding/out/"
function score(r, lists, s, start, test)
        W = maximum(x.length for x in r.results); at(x, d) = W - x.length + x.weeks[d]; total(m) = [sum((x.out[m][d, 1, s] for d in eachindex(x.weeks) if at(x, d) >= test); init = 0.0) for x in r.results]
        best, saa = total("clairvoyant"), total("SAA all"); keep = findall(i -> best[i] > 1e-9 && best[i] - saa[i] > 1e-9, eachindex(best)); b = mean((best[i] - saa[i]) / best[i] for i in keep)
        lost = map(lists) do (q, m, columns)
                P = [hcat(x.out["last"][:, 1, s], y.out[m][:, columns, s], x.out["SAA"][:, 1, s]) for (x, y) in zip(r.results, q.results)]; K = size(P[1], 2); A = zeros(W, K)
                for (x, p) in zip(r.results, P), d in eachindex(x.weeks); at(x, d) >= start && (A[at(x, d), :] .+= p[d, :]); end
                past = cumsum(A, dims = 1); pick = [w <= start ? K : last_best(past[w - 1, :]) for w in 1:W]
                [(best[i] - sum((P[i][d, pick[at(x, d)]] for d in eachindex(x.weeks) if at(x, d) >= test); init = 0.0)) / best[i] for (i, x) in enumerate(r.results)][keep]
        end
        t(a, b) = (d = lost[a] .- lost[b]; mean(d) / (std(d) / sqrt(length(d))))
        return [100 * mean(l) / b for l in lost], t, W - test + 1
end
println("ten values: smoothing 0.001 to 1 (10), 0.01 to 1 (10), 0.001 to 1 (25), WPF11 0.1 to 100 (10), 0.01 to 100 (9)"); S = zeros(3, 5)
for c in ["coles", "woolworths", "metro", "galleria", "spar"], s in (1, 2, 3)
        r, q = deserialize(out * "weekly-range-$c.jls"), deserialize(out * "weekly-tens-$c.jls"); @assert r.names == q.names; W = maximum(x.length for x in r.results)
        λ = r.penalties["WPF11"]; on(a, b, step) = [k for (k, x) in enumerate(λ) if 10.0^a * 0.999 <= x <= 10.0^b * 1.001 && abs(log10(x) / step - round(log10(x) / step)) < 1e-6]
        v, t, n = score(r, [(q, "smoothing", 1:10), (q, "smoothing", 11:20), (q, "smoothing", 21:45), (r, "WPF11", on(-1, 2, 1 / 3)), (r, "WPF11", on(-2, 2, 1 / 2))], s, 1, W ÷ 2 + 1); S[s, :] .+= v ./ 5
        @printf("%-10s cost %.1f | %s | t of WPF11 (10) minus smoothing: %.1f %.1f %.1f\n", c, r.costs[s], join([@sprintf("%5.1f", x) for x in v], " "), t(4, 1), t(4, 2), t(4, 3))
end
for s in 1:3; println("mean cost ", [0.3, 0.5, 0.7][s], " | ", join([@sprintf("%5.2f", x) for x in S[s, :]], " ")); end
println("\nsplits, all chains, first lists of 10: smoothing / WPF11 (t), test weeks")
chains = ["coles", "woolworths", "metro", "billa", "loblaws", "voila", "hofer", "nofrills", "saveonfoods", "aeon", "tandt", "slovenia", "walmart", "spar", "watsons", "jasons", "galleria", "parknshop"]
for s in (2, 1, 3)
        println("cost ", [0.3, 0.5, 0.7][s]); M = zeros(2, 2); tally = zeros(Int, 2, 3)
        for c in chains
                f = out * "weekly-all-quarter-$c.jls"; r = deserialize(isfile(f) ? f : out * "weekly-all-$c.jls"); W = maximum(x.length for x in r.results); cells = String[]
                for (k, (a, b)) in enumerate(((0.25, 0.5), (1 / 3, 2 / 3)))
                        v, t, n = score(r, [(r, "smoothing", 1:10), (r, "WPF11", 1:10)], s, floor(Int, a * W) + 1, floor(Int, b * W) + 1); M[k, :] .+= v ./ length(chains); tt = t(2, 1); tally[k, tt <= -2 ? 1 : tt >= 2 ? 3 : 2] += 1
                        push!(cells, @sprintf("%5.1f /%5.1f (%4.1f) %3d", v[1], v[2], tt, n))
                end
                @printf("%-12s | %s\n", c, join(cells, " | "))
        end
        println("mean | ", join([@sprintf("%5.1f /%5.1f", M[k, 1], M[k, 2]) for k in 1:2], " | "), " ahead/level/behind ", join([join(tally[k, :], "/") for k in 1:2], "  "))
end
