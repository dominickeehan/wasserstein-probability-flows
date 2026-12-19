using Serialization
# Keeps the products of a pooled-general.jl dump whose number of distinct prices in the 117 weeks
# before the first decision lies in LOW:HIGH. julia filter-dump.jl IN OUT LOW HIGH
low, high = parse(Int, ARGS[3]), parse(Int, ARGS[4])
dump = deserialize(ARGS[1])
serialize(ARGS[2], Dict(cost => [x for x in rows if low <= length(unique(x[2][1:117])) <= high] for (cost, rows) in dump))
