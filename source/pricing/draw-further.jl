using Random, Serialization, Printf

# Writes N further random products of a chain, none of them among its draw in out/draw-300.jls, to
# data/pricing-prices/CHAINMore.tsv, as a fresh sample.
#       julia source/pricing/draw-further.jl CHAIN N
#       julia --startup-file=no --threads=1 source/pricing/every-product-fast.jl CHAINMore 1:N rows noWPF22
chain, N = ARGS[1], parse(Int, ARGS[2])
drawn = deserialize("temp/bidding/out/draw-300.jls")[chain]
lines = readlines("data/pricing-prices/$chain.tsv")
rest = setdiff(1:length(lines), drawn)

Random.seed!(20261223)
more = sort(rest[randperm(length(rest))[1:min(N, length(rest))]])

open("data/pricing-prices/$(chain)More.tsv", "w") do file
        foreach(i -> println(file, lines[i]), more)
end
@printf("%-12s %d products, %d in the first draw, %d more written\n", chain, length(lines), length(drawn), length(more))
