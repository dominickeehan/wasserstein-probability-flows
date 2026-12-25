using Random, Serialization, Printf

# Adds 300 random products of further chains (all of them where there are fewer) to
# out/draw-300.jls, as lines of their price files. The draws of draw-300.jl already in the file are
# left as they are.
#       julia source/pricing/draw-300-more.jl CHAIN [CHAIN ...]
#       julia --startup-file=no --threads=1 source/pricing/every-product-fast.jl CHAIN 1:300 draw noWPF22
draw = deserialize("temp/bidding/out/draw-300.jls")
Random.seed!(20261222)
for chain in ARGS

        if haskey(draw, chain); println(chain, " already drawn"); continue; end
        lengths = [length(split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$chain.tsv")]
        N, W = length(lengths), minimum(lengths)
        draw[chain] = sort(randperm(N)[1:min(300, N)])
        @printf("%-12s %3d of %5d products, %3d weeks\n", chain, length(draw[chain]), N, W)

end
serialize("temp/bidding/out/draw-300.jls", draw)
