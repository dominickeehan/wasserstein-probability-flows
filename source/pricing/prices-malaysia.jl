# Weekly prices at the two Malaysian chains with the most PriceCatcher records (Econsave and Mydin), January 2022 to
# 12 December 2026. Each store counts once a week with its last recorded price, and the chain's price is the price
# charged by the most of its stores that week (ties go to the lower price). Same full-data rule as the other chains:
# seen in the first and the last four weeks and in at least 90% of the weeks, gaps filled with the last price.
# julia --project=temp/bond-env source/pricing/prices-malaysia.jl
using Parquet2, DataFrames, Dates
folder = "temp/malaysia-prices/download"; last_week = Date(2026, 12, 12)
premise = DataFrame(Parquet2.Dataset("$folder/lookup_premise.parquet")); item = DataFrame(Parquet2.Dataset("$folder/lookup_item.parquet"))
chain_of = Dict(r.premise_code => uppercase(first(split(strip(string(r.premise)), r"[\s\(\-]"))) for r in eachrow(premise) if !ismissing(r.premise))
name_of = Dict(r.item_code => join(string.(coalesce.([r.item, r.unit], "")), " ") for r in eachrow(item))
saturday(d) = d + Day(mod(6 - dayofweek(d), 7))
latest = Dict{Tuple{String, Date, Int, Int}, Tuple{Date, Float64}}()
for f in sort(filter(f -> startswith(f, "pricecatcher_"), readdir(folder)))
        m = DataFrame(Parquet2.Dataset("$folder/$f"))
        for r in eachrow(m)
                (ismissing(r.price) || ismissing(r.date) || r.price <= 0) && continue
                c = get(chain_of, r.premise_code, ""); c in ("ECONSAVE", "MYDIN") || continue
                w = saturday(r.date); w > last_week && continue
                key = (c, w, r.premise_code, r.item_code); old = get(latest, key, (Date(0), 0.0)); r.date >= old[1] && (latest[key] = (r.date, r.price))
        end
        println(f, " ", length(latest)); flush(stdout)
end
for c in ("ECONSAVE", "MYDIN")
        votes = Dict{Tuple{Date, Int}, Dict{Float64, Int}}()
        for ((cc, w, p, i), (_, x)) in latest; cc == c || continue; v = get!(votes, (w, i), Dict{Float64, Int}()); v[x] = get(v, x, 0) + 1; end
        weeks = sort(unique(first.(keys(votes)))); index = Dict(w => k for (k, w) in enumerate(weeks)); W = length(weeks); series = Dict{Int, Vector{Union{Nothing, Float64}}}()
        for ((w, i), v) in votes; best = minimum(v) do (x, n); (-n, x); end; get!(series, i, Vector{Union{Nothing, Float64}}(nothing, W))[index[w]] = best[2]; end
        kept, early = Tuple{String, Vector{Float64}}[], 0
        for (i, s) in sort(collect(series); by = first)
                seen = findall(!isnothing, s); seen[1] > 4 && continue; early += 1
                (seen[end] < W - 3 || length(seen) < 0.9 * (W - seen[1] + 1)) && continue
                x = Float64[]; now = 0.0; for w in seen[1]:W; now = isnothing(s[w]) ? now : s[w]; push!(x, now); end
                push!(kept, ("$i $(get(name_of, i, ""))", x))
        end
        open("data/pricing-prices/$(lowercase(c)).tsv", "w") do g; for (n, x) in kept; println(g, replace(n, "\t" => " "), "\t", join(string.(x), " ")); end; end
        println(c, " ", weeks[1], " to ", weeks[end], " ", W, " weeks | ", early, " products from the start, ", length(kept), " with full data and written")
end
