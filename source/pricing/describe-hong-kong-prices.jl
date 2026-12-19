using Statistics, Printf, Random, Serialization
# Quartiles per chain: distinct prices in the first 117 weeks, changes per year, share of weeks on
# deal (below the highest price of the last 4 weeks), regular-price changes per year. Also saves
# prices-CHAIN.jls for screen-rival-price.jl. julia describe.jl WEEKLY FOLDER SAMPLE
d = Dict{String, Vector{Pair{String, Vector{Float64}}}}()
for line in eachline(ARGS[1])
        chain, code, name, prices = split(line, '\t')
        push!(get!(d, chain, []), "$code $name" => parse.(Float64, split(prices)))
end
for (chain, list) in sort(collect(d), by = first)
        levels = [length(unique(s[1:min(117, end)])) for (n, s) in list]
        changes = [52 * count(!=(0), diff(s)) / length(s) for (n, s) in list]
        regular = [[maximum(s[max(1, t - 3):t]) for t in eachindex(s)] for (n, s) in list]
        deal = [mean(s .< r .- 1e-9) for ((n, s), r) in zip(list, regular)]
        @printf("%-10s %4d series, %d weeks | levels %s | changes a year %.1f | on deal %.0f%% | regular changes a year %.1f | share with 6 or fewer levels %.0f%%\n", chain, length(list), median(length(s) for (n, s) in list), quantile(levels, [.25, .5, .75]), median(changes), 100 * median(deal), median(52 * count(!=(0), diff(r)) / length(r) for r in regular), 100 * mean(levels .<= 6))
        for (n, s) in shuffle(MersenneTwister(3), list)[1:min(3, end)]; println("     ", n, ": ", join(s[max(1, end - 49):end], " ")); end
        sample = parse(Int, ARGS[3])
        chosen = length(list) > sample ? shuffle(MersenneTwister(1), list)[1:sample] : list
        serialize("$(ARGS[2])/prices-$(lowercase(chain)).jls", Dict(chosen))
end
