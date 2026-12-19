using Serialization, Printf, Statistics
# Scores of weekly-final.jl on the last 50% of the weeks. The parameter of each week is the value with the most
# profit over every week since the first 25%, updated weekly, chosen for each product on its own ("own") or one value
# for the whole chain ("shared"). Profit lost against a seller who knows next week's price, as a share of that
# seller's profit, averaged over products, with equal weights = 100. Products whose price never moves have no loss.
# t compares WPF11 with smoothing over products / over weeks (Newey-West with 4 lags), negative when WPF11 is better.
chains = ["coles", "woolworths", "billa", "spar", "hofer", "sparSi", "aeon", "parknshop", "watsons", "jasons", "metro", "walmart", "loblaws", "nofrills", "voila", "saveonfoods", "tandt", "galleria"]
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
function newey_west(d, lags = 4); e = d .- mean(d); n = length(d); v = sum(abs2, e) / n + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):n] .* e[1:(n - l)]) / n for l in 1:lags); return mean(d) / sqrt(v / n); end
for way in ("own", "shared"), s in (2, 1, 3)
        println("\nparameter: $way, cost ", [0.3, 0.5, 0.7][s], "\nchain        products (price moved) test weeks |  last window smooth WPF11 | t products / weeks"); all = []
        for c in chains
                isfile("temp/bidding/out/final-$c.jls") || continue
                r = deserialize("temp/bidding/out/final-$c.jls"); test = (ceil(Int, 0.5 * r.W) + 1 - r.first_week + 1):(r.W - r.first_week + 1)
                best = [sum(x["clairvoyant"][test, 1, s]) for x in r.results]; saa = [sum(x["SAA"][test, 1, s]) for x in r.results]; use = findall(>(1e-9), best); base = mean((best[i] - saa[i]) / best[i] for i in use)
                score(v) = 100 * mean((best[i] - v[i]) / best[i] for i in use) / base
                tuned = map(["windowing", "smoothing", "WPF11"]) do m
                        P = [hcat(x["last"][:, 1, s], x[m][:, :, s], x["SAA"][:, 1, s]) for x in r.results]; chain_past = cumsum(sum(P), dims = 1)
                        [(past = way == "own" ? cumsum(p, dims = 1) : chain_past; [p[d, last_best(past[d - 1, :])] for d in test]) for p in P]
                end
                v = [score(sum.(t)) for t in tuned]; d = [(sum(tuned[2][i]) - sum(tuned[3][i])) / best[i] for i in use]; w = sum((tuned[2][i] .- tuned[3][i]) ./ best[i] for i in use)
                push!(all, (c, score([sum(x["last"][test, 1, s]) for x in r.results]), v..., mean(d) / (std(d) / sqrt(length(d))), newey_west(w)))
                @printf("%-12s %3d (%3d) %3d | %5.1f %5.1f %5.1f %5.1f | %5.1f %5.1f\n", c, length(use), count(>(0), r.changes[use]), length(test), all[end][2:7]...)
        end
        @printf("mean of %d chains | %5.1f %5.1f %5.1f %5.1f | WPF11 ahead: %s | behind: %s\n", length(all), [mean(a[k] for a in all) for k in 2:5]..., join([a[1] for a in all if a[6] <= -2 && a[7] <= -2], " "), join([a[1] for a in all if a[6] >= 2 && a[7] >= 2], " "))
end
