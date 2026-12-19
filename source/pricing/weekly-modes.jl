using Serialization, Printf, Statistics
# WPF11 minus smoothing in the weekly test by the number of price modes of a product. Modes are
# groups of prices less than 3% apart that hold at least 5% of the last 52 weeks, averaged over the
# scored weeks of the product (rows of weekly-why.jl).
A, B, H, C, S = "temp/austria-prices/", "temp/australia-prices/", "temp/hong-kong-prices/", "temp/canada-prices/", "temp/purchase-timing/data-store/"
files = Dict("slovenia" => [A * "prices-short-sparSi.jls"], "hofer" => [A * "prices-short-hofer.jls"], "billa" => [A * "prices-billa-$x.jls" for x in ["aa", "ab", "ac", "2aa", "2ab", "2ac"]],
             "spar" => [A * "prices-spar-$x.jls" for x in ["oaa", "oab", "oac", "2oaa", "2oab", "2oac"]], "dominicks" => [S * "prices-store-$x.jls" for x in ["ber", "bjc", "cer", "cig", "frj", "lnd", "oat"]])
for c in ["coles", "woolworths"]; files[c] = [B * "prices-$c.jls"]; end
for c in ["watsons", "aeon", "parknshop", "jasons"]; files[c] = [H * "prices-$c.jls"]; end
for c in ["loblaws", "nofrills", "metro", "walmart", "saveonfoods", "voila", "tandt", "galleria"]; files[c] = [C * "prices-$c.jls"]; end
function modes(v)
        u = sort(v); groups, n = Int[], 1
        for i in 2:length(u); if u[i] / u[i - 1] > 1.03; push!(groups, n); n = 1; else; n += 1; end; end
        push!(groups, n)
        return count(>=(0.05 * length(v)), groups)
end
rows = deserialize("temp/bidding/out/weekly-why.jls"); count_of = Dict{Tuple{String, String}, Float64}()
for (c, paths) in files
        prices = Dict(p for f in paths for p in deserialize(f)); start = c in ("coles", "woolworths") ? 83 : haskey(Dict(x => 1 for x in ["loblaws", "nofrills", "metro", "walmart", "saveonfoods", "voila", "tandt", "galleria", "slovenia", "hofer"]), c) ? 57 : 135
        for n in unique(r.name for r in rows if r.chain == c); v = prices[n]; count_of[(c, n)] = mean(modes(v[max(1, t - 52):(t - 1)]) for t in start:length(v)); end
end
t(d) = mean(d) / (std(d) / sqrt(length(d)))
ranks(v) = (o = sortperm(v); q = zeros(length(v)); i = 1; while i <= length(v); j = i; while j < length(v) && v[o[j + 1]] == v[o[i]]; j += 1; end; q[o[i:j]] .= (i + j) / 2; i = j + 1; end; q)
for cost in (0.5, 0.3, 0.7), (label, f) in (("all 19 chains", r -> true), ("Coles, Woolworths", r -> r.chain in ("coles", "woolworths")), ("other 17", r -> !(r.chain in ("coles", "woolworths"))))
        R = [r for r in rows if r.cost == cost && f(r)]; m = [count_of[(r.chain, r.name)] for r in R]; d = [r.difference for r in R]
        @printf("cost %.1f %-18s rank correlation %5.2f |", cost, label, cor(ranks(m), ranks(d)))
        for (a, b) in ((0, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 4.5), (4.5, 99)); k = findall(x -> a <= x < b, m); length(k) < 8 ? print("  too few |") : @printf(" %s: %5.2f (t %.1f, %d) |", a == 0 ? "1" : b > 50 ? "5+" : string(round(Int, (a + b) / 2)), mean(d[k]), t(d[k]), length(k)); end; println()
end
chains = sort(unique(r.chain for r in rows)); M = [mean(count_of[(c, n)] for n in unique(r.name for r in rows if r.chain == c)) for c in chains]; D = [mean(r.difference for r in rows if r.chain == c && r.cost == 0.5) for c in chains]
@printf("over chains: rank correlation %.2f; modes per chain %s\n", cor(ranks(M), ranks(D)), join(["$c $(round(M[i], digits = 1))" for (i, c) in sort(collect(enumerate(chains)), by = x -> D[x[1]])], ", "))
