using Serialization, Printf, Statistics
# Total profit lost over the products of each supermarket, equal weights = 100, every method tuned separately for each product.
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))
chains = [c for c in ("woolworths", "coles", "billa", "spar", "hofer", "sparSi", "aeon", "watsons", "jasons", "parknshop", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria") if isfile("temp/bidding/out/hundred-$c.jls")]
for s in 1:3
        println("\ncost ", [0.3, 0.5, 0.7][s], "  products weeks | last window smooth WPF11 | t against smooth (weeks, products), better/worse | against window | halves window smooth WPF11"); differences = []
        for c in chains
                r = deserialize("temp/bidding/out/hundred-$c.jls"); best, equal, M = r.best[s], r.equal[s], r.tuned[s]; H = size(best, 2); score(x, h = 1:H) = 100 * sum(best[:, h] .- x[:, h]) / sum(best[:, h] .- equal[:, h])
                t(o) = (d = M[o] .- M[3]; p = vec(sum(d, dims = 2)); (newey_west(vec(sum(d, dims = 1))), t_products(p), count(<(-1e-9), p), count(>(1e-9), p))); push!(differences, (score(M[3]) - score(M[2]), score(M[3]) - score(M[1])))
                @printf("%-12s %3d %3d | %5.1f %5.1f %5.1f %5.1f | %4.1f %4.1f %3d/%3d | %4.1f %4.1f %3d/%3d | %5.1f %5.1f %5.1f, %5.1f %5.1f %5.1f\n", c, size(best, 1), H, score(r.last_week[s]), score.(M)..., t(2)..., t(1)..., score.(M, Ref(1:div(H, 2)))..., score.(M, Ref((div(H, 2) + 1):H))...)
        end
        @printf("WPF11 lower than smoothing at %d of %d, mean %+.1f | lower than windowing at %d, mean %+.1f\n", count(x -> x[1] < 0, differences), length(differences), mean(first.(differences)), count(x -> x[2] < 0, differences), mean(last.(differences)))
end
