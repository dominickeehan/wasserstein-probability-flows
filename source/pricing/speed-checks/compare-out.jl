using Serialization, Printf
for name in ("woolworths-rows-101-103", "konzum-rows-101-110", "billa-rows-101-103", "spar-rows-101-110", "parknshop-rows-101-101")
        a = deserialize("temp/bidding/speed-checks/$name-old.jls")
        b = deserialize("temp/bidding/out/every-product-fast/$name.jls")
        println(name, ": clairvoyant, previous, equal same ", a.clairvoyant == b.clairvoyant && a.previous == b.previous && a.equal == b.equal)
        for m in sort(collect(keys(a.tuned)))
                diff = count(a.tuned[m] .!= b.tuned[m])
                ch = haskey(a.choice, m) ? count(a.choice[m] .!= b.choice[m]) : count(a.DLBA_choice[m] .!= b.DLBA_choice[m])
                total = [sum(Float64.(x.tuned[m][:, :, s])) for x in (a, b), s in 1:3]
                @printf("  %-10s tuned profits differ in %d of %d, choices in %d; totals by cost old %s new %s\n", m, diff, length(a.tuned[m]), ch, round.(total[1, :], digits = 2), round.(total[2, :], digits = 2))
        end
end
