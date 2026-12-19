using Serialization, Statistics, Printf
# Describes the weekly price series of collections (name => prices): distinct prices in the first
# 117 weeks, share of weeks at least 5% below the regular price (highest price of the last 4
# weeks), distinct discounts (rounded to 1%) among those weeks, and regular-price changes a year.
# julia describe-series.jl LABEL=FILE,FILE... ...
quartiles(v) = @sprintf("%5.1f %5.1f %5.1f", quantile(v, 0.25), median(v), quantile(v, 0.75))
println("                 products | distinct prices in first 117 weeks | share of weeks on deal | distinct discounts | regular-price changes a year | share with 6 or fewer / 10 or more distinct prices")
for argument in ARGS
        label, files = split(argument, '=')
        series = [p for file in split(files, ',') for p in values(deserialize(file)) if length(p) >= 100]
        levels = [Float64(length(unique(round.(p[1:min(117, end)], digits = 2)))) for p in series]
        deal_share = Float64[]; discounts = Float64[]; changes = Float64[]
        for p in series
                regular = [maximum(p[max(1, t - 4):max(1, t - 1)]) for t in eachindex(p)]
                deal = [p[t] < 0.95 * regular[t] for t in eachindex(p)]
                push!(deal_share, mean(deal))
                push!(discounts, length(unique(round.(Int, 100 .* (1 .- p[deal] ./ regular[deal])))))
                push!(changes, count(t -> abs(regular[t] - regular[t - 1]) > 1e-6 * regular[t], 2:length(p)) / length(p) * 52)
        end
        @printf("%-14s %6d | %s | %5.2f %5.2f %5.2f | %s | %s | %.2f / %.2f\n", label, length(series), quartiles(levels), quantile(deal_share, 0.25), median(deal_share), quantile(deal_share, 0.75),
                quartiles(discounts), quartiles(changes), mean(levels .<= 6), mean(levels .>= 10))
end
