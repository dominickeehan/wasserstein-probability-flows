using Serialization, Printf
D = "temp/bidding/speed-checks"
for (name, other) in (("woolworths-rows-101-103", "$D/woolworths-rows-101-103-old.jls"), ("parknshop-rows-101-101", "$D/parknshop-rows-101-101-old.jls"), ("woolworths-rows-201-220", "$D/woolworths-rows-201-220-fast.jls"))
        a = deserialize(other); b = deserialize("$D/$name-fast11.jls")
        for m in ("WPF11", "WPF22")
                total = [sum(Float64.(x.tuned[m][:, :, s])) for x in (a, b), s in 1:3]
                @printf("%s %s: tuned profits differ in %d of %d, choices in %d; totals old %s new %s\n", name, m, count(a.tuned[m] .!= b.tuned[m]), length(a.tuned[m]), count(a.choice[m] .!= b.choice[m]), round.(total[1, :], digits = 2), round.(total[2, :], digits = 2))
        end
end
