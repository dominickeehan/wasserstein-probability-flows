using Serialization, Printf, Statistics
# Weekly test under different parameter lists, tuned from the first decision and tested on the last
# half of the weeks. Every list also holds the last price only and equal weights. Smoothing and
# WPF11 always have the same number of values. Scores smoothing / WPF11 with equal weights = 100.
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
power(list, a, b, step) = [k for (k, x) in enumerate(list) if 10.0^a * 0.999 <= x <= 10.0^b * 1.001 && abs(log10(x) / step - round(log10(x) / step)) < 1e-6]
designs = [("0.1 to 100, 10 values", (-3, 0, 1 / 3), (-1, 2, 1 / 3)), ("0.1 to 100, 19 values", (-3, 0, 1 / 6), (-1, 2, 1 / 6)), ("0.01 to 100, 9 values", (-4, 0, 1 / 2), (-2, 2, 1 / 2)), ("0.01 to 100, 13 values", (-4, 0, 1 / 3), (-2, 2, 1 / 3)),
           ("0.01 to 100, 25 values", (-4, 0, 1 / 6), (-2, 2, 1 / 6)), ("0.001 to 1000, 37 values", (-4, 0, 1 / 6), (-3, 3, 1 / 6))]
files = filter(x -> startswith(x, "weekly-range-"), readdir("temp/bidding/out")); sums = zeros(length(designs), 3, 2); gaps = [Float64[] for _ in designs, _ in 1:3]
for f in files
        r = deserialize("temp/bidding/out/" * f); W = maximum(x.length for x in r.results); at(x, d) = W - x.length + x.weeks[d]; start, test = minimum(at(x, 1) for x in r.results), W ÷ 2 + 1
        for s in (2, 1, 3)
                total(m) = [sum((x.out[m][d, 1, s] for d in eachindex(x.weeks) if at(x, d) >= test); init = 0.0) for x in r.results]
                best, saa = total("clairvoyant"), total("SAA all"); keep = findall(i -> best[i] > 1e-9 && best[i] - saa[i] > 1e-9, eachindex(best)); b = mean((best[i] - saa[i]) / best[i] for i in keep); cells = String[]; used = Float64[]
                for (q, (name, cs, cw)) in enumerate(designs)
                        lost = map([("smoothing", power(r.sizes, cs...)), ("WPF11", power(r.penalties["WPF11"], cw...))]) do (m, columns)
                                P = [hcat(x.out["last"][:, 1, s], x.out[m][:, columns, s], x.out["SAA"][:, 1, s]) for x in r.results]; K = size(P[1], 2); sum_at = zeros(W, K)
                                for (x, p) in zip(r.results, P), d in eachindex(x.weeks); sum_at[at(x, d), :] .+= p[d, :]; end
                                past = cumsum(sum_at, dims = 1); pick = [w <= start ? K : last_best(past[w - 1, :]) for w in 1:W]
                                if m == "WPF11" && q == length(designs); used = [k == 1 ? 0.0 : k == K ? Inf : r.penalties["WPF11"][columns[k - 1]] for k in pick[test:W]]; end
                                [(best[i] - sum((P[i][d, pick[at(x, d)]] for d in eachindex(x.weeks) if at(x, d) >= test); init = 0.0)) / best[i] for (i, x) in enumerate(r.results)][keep]
                        end
                        d = lost[2] .- lost[1]; a, c = 100 * mean(lost[1]) / b, 100 * mean(lost[2]) / b; sums[q, s, :] .+= [a, c]; push!(gaps[q, s], c - a)
                        push!(cells, @sprintf("%5.1f /%5.1f (%4.1f)", a, c, mean(d) / (std(d) / sqrt(length(d)))))
                end
                @printf("%-10s cost %.1f | %s | λ used, middle 80%%: %.3g to %.3g\n", r.name, r.costs[s], join(cells, " | "), quantile(used, 0.1), quantile(used, 0.9))
        end
end
println("\ncolumns: ", join(first.(designs), " | "))
for s in (2, 1, 3); println("mean of ", length(files), " chains, cost ", [0.3, 0.5, 0.7][s], " | ", join([@sprintf("%5.2f /%5.2f (%.2f)", sums[q, s, 1] / length(files), sums[q, s, 2] / length(files), mean(gaps[q, s])) for q in eachindex(designs)], " | ")); end
