using Serialization, Printf, Statistics

# Score gap of WPF11 against smoothing (cost 0.5) by the size of price steps and by how often the price
# is one never seen before, for the products of draw-300.jl at the Asian supermarkets and the others.
# Step is the median of |change| / p over the weeks the price changes, new the share of test weeks whose
# price was never seen before. Positive gaps mean WPF11 loses more profit than smoothing.
#       julia source/pricing/asia-steps.jl
folder = "temp/bidding/out/every-product-fast"
others = ["coles", "woolworths", "billa", "hofer", "spar", "sparSi", "kaufland", "konzum", "lidl", "galleria", "loblaws", "metro", "nofrills", "saveonfoods", "tandt", "voila", "walmart", "walmartus"]
asian = ["aeon", "jasons", "parknshop", "watsons", "wellcome", "econsave", "mydin"]
s = 2

rows = []
for c in [others; asian]

        files = filter(f -> startswith(f, "$c-draw-") && endswith(f, "-noWPF22.jls"), readdir(folder))
        blocks = sort([deserialize("$folder/$f") for f in files], by = b -> first(b.chosen))
        joined(f) = reduce(vcat, [Float64.(f(b)) for b in blocks])
        C, E = joined(b -> b.clairvoyant)[:, :, s], joined(b -> b.equal)[:, :, s]
        d = vec(sum(joined(b -> b.tuned["smoothing"])[:, :, s] .- joined(b -> b.tuned["WPF11"])[:, :, s], dims = 2))
        lost = vec(sum(C .- E, dims = 2))
        lines = readlines("data/pricing-prices/$c.tsv"); W = blocks[1].W
        first_test = blocks[1].first_week + first(blocks[1].test) - 1
        typical = reduce(vcat, [b.typical for b in blocks])
        for (k, i) in enumerate(reduce(vcat, [b.chosen for b in blocks]))

                name, p = split(lines[i], '\t'); q = round.(parse.(Float64, split(p))[(end - W + 1):end], digits = 2)
                Δ = [abs(q[t] - q[t - 1]) for t in 2:W if q[t] != q[t - 1]]
                new = count(t -> !(q[t] in view(q, 1:(t - 1))), first_test:W) / (W - first_test + 1)
                push!(rows, (chain = c, asian = c in asian, d = d[k], lost = lost[k], step = isempty(Δ) ? 0.0 : median(Δ) / typical[k], new = new,
                             kilo = occursin(r"1\s?kg"i, name) && c in ("econsave", "mydin")))

        end
end

gap(r) = 100 * sum(x.d for x in r) / sum(x.lost for x in r)
@printf("%-12s %7s %7s %7s\n", "", "step", "new", "gap")
for c in [others; asian]
        r = filter(x -> x.chain == c, rows)
        @printf("%-12s %7.3f %7.3f %+7.1f\n", c, median(x.step for x in r), mean(x.new for x in r), gap(r))
end
for (feature, edges) in ((:step, [0, 1e-9, 0.03, 0.06, 0.1, 0.2, 100]), (:new, [0, 1e-9, 0.02, 0.05, 0.1, 0.2, 1.01]))
        println("\n", feature)
        for j in 1:(length(edges) - 1), a in (false, true)
                r = filter(x -> x.asian == a && edges[j] <= getfield(x, feature) < edges[j + 1], rows)
                isempty(r) && continue
                @printf("  [%5.2f, %5.2f)  %-7s %5d products  gap %+6.1f\n", edges[j], edges[j + 1], a ? "Asian" : "others", length(r), gap(r))
        end
end
println("\nMalaysia by the kilo")
for c in ("econsave", "mydin"), kilo in (true, false)
        r = filter(x -> x.chain == c && x.kilo == kilo, rows)
        @printf("  %-9s %-10s %4d products  step %.3f  new %.3f  gap %+6.1f\n", c, kilo ? "1 kg" : "packaged", length(r), median(x.step for x in r), mean(x.new for x in r), gap(r))
end
