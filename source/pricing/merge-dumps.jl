using Serialization
# Joins the per-product dumps of several pooled-general.jl runs into one, so that final-table.jl
# reports products whose parameter was tuned within their own file only.
# julia merge-dumps.jl OUT DUMP...
dumps = [deserialize(f) for f in ARGS[2:end]]
serialize(ARGS[1], Dict(cost => vcat([d[cost] for d in dumps]...) for cost in keys(dumps[1])))
