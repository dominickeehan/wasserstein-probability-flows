using Serialization, Statistics, Printf
# Turns the text file of prepare-austria.py into a collection name => weekly prices.
# julia collect-austria.jl weekly.txt out.jls
collection = Dict{String, Vector{Float64}}()
for line in eachline(ARGS[1])
        name, prices = split(line, '\t')
        collection[String(name)] = parse.(Float64, split(prices, ','))
end
serialize(ARGS[2], collection)
@printf("%d products, weeks %d to %d\n", length(collection), minimum(length.(values(collection))), maximum(length.(values(collection))))
println("product | weeks | distinct prices | share of weeks at least 5% below the highest price of the last 13 weeks | lag-1 autocorrelation of that | median price last third / first third")
for name in sort(collect(keys(collection)))[1:8]
        p = collection[name]; third = div(length(p), 3)
        deal = [t > 13 && p[t] < 0.95*maximum(p[t-13:t-1]) for t in eachindex(p)]
        @printf("  %-46s %3d %3d  %.2f  %+.2f  %.2f\n", first(name, 46), length(p), length(unique(p)), mean(deal), cor(deal[1:end-1], deal[2:end]), median(p[end-third+1:end])/median(p[1:third]))
end
ratios = [median(p[end-div(length(p), 3)+1:end])/median(p[1:div(length(p), 3)]) for p in values(collection)]
deals = [mean([t > 13 && p[t] < 0.95*maximum(p[t-13:t-1]) for t in eachindex(p)]) for p in values(collection)]
@printf("median price ratio last third / first third %.2f, median deal share %.2f\n", median(ratios), median(deals))
