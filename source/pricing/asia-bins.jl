using Serialization, Printf, Statistics

# Score gap of WPF11 against smoothing (cost 0.5) on the products of draw-300.jl grouped by features of
# their prices, for the Asian supermarkets and the others, and by test week at the Asian ones. Positive
# gaps mean WPF11 loses more profit than smoothing, in points of the SAA score.
#       julia source/pricing/asia-bins.jl
folder = "temp/bidding/out/every-product-fast"
others = ["coles", "woolworths", "billa", "hofer", "spar", "sparSi", "kaufland", "konzum", "lidl", "galleria", "loblaws", "metro", "nofrills", "saveonfoods", "tandt", "voila", "walmart", "walmartus"]
asian = ["aeon", "jasons", "parknshop", "watsons", "wellcome", "econsave", "mydin"]
s = 2

# Per product: smoothing profit minus WPF11 profit and SAA lost profit over the test weeks, and features.
# Stale is the share of the distinct prices before the test that do not come back in it, levels the
# number of distinct prices before the test and drift the change of the median price from the first to
# the last quarter of the weeks.
rows = []
weekly = Dict()
for c in [others; asian]

        files = filter(f -> startswith(f, "$c-draw-") && endswith(f, "-noWPF22.jls"), readdir(folder))
        blocks = sort([deserialize("$folder/$f") for f in files], by = b -> first(b.chosen))
        joined(f) = reduce(vcat, [Float64.(f(b)) for b in blocks])
        C, E = joined(b -> b.clairvoyant)[:, :, s], joined(b -> b.equal)[:, :, s]
        smooth, wpf = joined(b -> b.tuned["smoothing"])[:, :, s], joined(b -> b.tuned["WPF11"])[:, :, s]
        weekly[c] = (d = vec(sum(smooth .- wpf, dims = 1)), lost = sum(C .- E))
        lines = readlines("data/pricing-prices/$c.tsv")
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
        W = minimum(length, list)
        first_test = blocks[1].first_week + first(blocks[1].test) - 1
        for (k, i) in enumerate(reduce(vcat, [b.chosen for b in blocks]))

                q = round.(list[i][(end - W + 1):end], digits = 2)
                before, after = unique(q[1:(first_test - 1)]), unique(q[first_test:end])
                quarter = div(W, 4)
                push!(rows, (chain = c, asian = c in asian, d = sum(smooth[k, :] .- wpf[k, :]), lost = sum(C[k, :] .- E[k, :]),
                             stale = count(x -> !(x in after), before) / length(before), levels = length(before),
                             drift = abs(median(q[(end - quarter + 1):end]) / median(q[1:quarter]) - 1)))

        end
end

# Gap in each group of products, 100 Σ (smoothing - WPF11 profit) / Σ SAA lost profit.
gap(r) = 100 * sum(x.d for x in r) / sum(x.lost for x in r)
for (feature, edges) in ((:stale, [0, 1e-9, 0.25, 0.5, 0.75, 1.01]), (:levels, [1, 2, 3, 5, 9, 17, 1000]), (:drift, [0, 1e-9, 0.05, 0.1, 0.2, 100]))

        println("\n", feature)
        for j in 1:(length(edges) - 1), a in (false, true)

                r = filter(x -> x.asian == a && edges[j] <= getfield(x, feature) < edges[j + 1], rows)
                isempty(r) && continue
                @printf("  [%5.2f, %5.2f)  %-9s %5d products  gap %+6.1f\n", edges[j], edges[j + 1], a ? "Asian" : "others", length(r), gap(r))

        end
end

# Gap by thirds of the test weeks at each Asian supermarket.
println("\nby thirds of the test weeks")
for c in asian
        d = weekly[c].d; n = length(d); cuts = round.(Int, range(0, n, 4))
        @printf("  %-10s %s\n", c, join([@sprintf("%+6.1f", 100 * sum(d[(cuts[j] + 1):cuts[j + 1]]) / weekly[c].lost * 3) for j in 1:3], " "))
end
