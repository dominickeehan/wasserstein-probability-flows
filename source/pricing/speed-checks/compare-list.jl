using Serialization, Printf
D = "temp/bidding/speed-checks"
pairs = [("hofer-list-1-30", "temp/bidding/out/every-product/hofer-list-1-30.jls"), ("woolworths-list-1-30", "temp/bidding/out/every-product/woolworths-list-1-30.jls"),
         ("billa-list-1-16", "$D/billa-list-1-16-old.jls"), ("konzum-list-1-30", "$D/konzum-list-1-30-old.jls"), ("loblaws-list-1-20", "$D/loblaws-list-1-20-old.jls"), ("jasons-list-1-3", "$D/jasons-list-1-3-old.jls")]
for (name, old) in pairs
        a = deserialize(old); b = deserialize("temp/bidding/out/every-product-fast/$name.jls")
        same = [m for m in sort(collect(keys(a.tuned))) if a.tuned[m] == b.tuned[m]]
        @printf("%s: %d s → %d s; clairvoyant, previous, equal identical %s; identical tuned profits: %s\n", name, a.seconds, b.seconds, a.clairvoyant == b.clairvoyant && a.previous == b.previous && a.equal == b.equal, join(same, ", "))
        for m in sort(collect(keys(a.tuned)))
                m in same && continue
                total = [sum(Float64.(x.tuned[m][:, :, s])) for x in (a, b), s in 1:3]
                @printf("    %s: tuned profits differ in %d of %d; totals by cost old %s new %s\n", m, count(a.tuned[m] .!= b.tuned[m]), length(a.tuned[m]), round.(total[1, :], digits = 2), round.(total[2, :], digits = 2))
        end
end
