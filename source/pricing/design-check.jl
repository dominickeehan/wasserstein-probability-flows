using Serialization, Printf, Statistics
# Checks of one fixed design on the weekly test, always scored on the last half of a chain's weeks.
# split: tuning starts after 25%, 33%, 40% or 45% of the weeks (files weekly-all-quarter-*.jls, or the
#        first runs where those already start by 25%). Parameter is the best over all weeks since then.
# grid:  the 10 values against every third of the fine grid's values and wider ranges (weekly-grid-*).
# Scores are equal weights on every earlier price = 100, t of WPF11 minus smoothing over products.
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
out = "temp/bidding/out/"
function tuned(r, m, s, start, test, columns)
        W = maximum(x.length for x in r.results); at(x, d) = W - x.length + x.weeks[d]
        P = [hcat(x.out[m][:, columns, s], x.out["SAA"][:, 1, s]) for x in r.results]; K = size(P[1], 2); total = zeros(W, K)
        for (x, p) in zip(r.results, P), d in eachindex(x.weeks); at(x, d) >= start && (total[at(x, d), :] .+= p[d, :]); end
        past = cumsum(total, dims = 1); pick = [w <= start ? K : last_best(past[w - 1, :]) for w in 1:W]
        return [sum((P[i][d, pick[at(x, d)]] for d in eachindex(x.weeks) if at(x, d) >= test); init = 0.0) for (i, x) in enumerate(r.results)], pick[test:W]
end
function compare(r, s, start, test, cs, cw)
        W = maximum(x.length for x in r.results); at(x, d) = W - x.length + x.weeks[d]; total(m) = [sum((x.out[m][d, 1, s] for d in eachindex(x.weeks) if at(x, d) >= test); init = 0.0) for x in r.results]
        best, saa = total("clairvoyant"), total("SAA all"); keep = findall(i -> best[i] > 1e-9 && best[i] - saa[i] > 1e-9, eachindex(best)); b = mean((best[i] - saa[i]) / best[i] for i in keep)
        (a, pa), (c, pc) = tuned(r, "smoothing", s, start, test, cs), tuned(r, "WPF11", s, start, test, cw)
        d = [(a[i] - c[i]) / best[i] for i in keep]; f(v) = 100 * mean((best[i] - v[i]) / best[i] for i in keep) / b
        return f(a), f(c), mean(d) / (std(d) / sqrt(length(d))), length(keep), pc, pa
end
if ARGS[1] == "split"
        chains = ["coles", "woolworths", "metro", "billa", "loblaws", "voila", "hofer", "nofrills", "saveonfoods", "aeon", "tandt", "slovenia", "walmart", "spar", "watsons", "jasons", "galleria", "parknshop"]
        for s in (2, 1, 3)
                sums = zeros(4, 2); tally = zeros(Int, 4, 3); n = 0; println("\ncost ", [0.3, 0.5, 0.7][s], ", tested on the last half, smoothing / WPF11 (t), tuning from 25%, 33%, 40%, 45% of the weeks")
                for c in chains
                        f = isfile(out * "weekly-all-quarter-$c.jls") ? out * "weekly-all-quarter-$c.jls" : c in ("billa", "spar") ? out * "weekly-all-$c.jls" : ""; isempty(f) && continue
                        r = deserialize(f); W = maximum(x.length for x in r.results); test = W ÷ 2 + 1; n += 1
                        cells = [compare(r, s, floor(Int, q * W) + 1, test, 1:length(r.sizes), 1:10) for q in (0.25, 0.33, 0.4, 0.45)]
                        for (k, x) in enumerate(cells); sums[k, :] .+= [x[1], x[2]]; tally[k, x[3] <= -2 ? 1 : x[3] >= 2 ? 3 : 2] += 1; end
                        @printf("%-12s %3d products, %3d test weeks | %s\n", c, cells[1][4], W - test + 1, join([@sprintf("%5.1f /%5.1f (%4.1f)", x[1], x[2], x[3]) for x in cells], " | "))
                end
                @printf("mean of %d chains | %s | ahead/level/behind %s\n", n, join([@sprintf("%5.1f /%5.1f", sums[k, 1] / n, sums[k, 2] / n) for k in 1:4], " | "), join([join(tally[k, :], "/") for k in 1:4], "  "))
        end
else
        for f in filter(x -> startswith(x, "weekly-grid-"), readdir(out)), s in (2, 1, 3)
                r = deserialize(out * f); W = maximum(x.length for x in r.results); start, test = minimum(W - x.length + x.weeks[1] for x in r.results), W ÷ 2 + 1
                # Fine grid of penalties has 55 values over 0.003 to 3000, of which 10:3:... is close to the grid of 10 from 0.03 to 300.
                λ = r.penalties["WPF11"]; inner = findall(x -> 0.0299 <= x <= 301, λ); ten = inner[1:4:end]
                sets = ["10 values" => (1:3:28, ten), "28 / 37 values" => (1:28, inner), "28 / 55, wider" => (1:28, 1:55)]
                print(rpad(r.name, 12), " cost ", r.costs[s], " | ")
                for (name, (cs, cw)) in sets; x = compare(r, s, start, test, cs, cw); @printf("%s %.1f / %.1f (%.1f) | ", name, x[1], x[2], x[3]); end; println()
        end
end
