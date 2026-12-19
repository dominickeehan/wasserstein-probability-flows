# Random product lists for a new supermarket, drawn as in hundred.jl: 90 products set aside with seed 2026, then up to 100
# of the others in random order with seed 30 (all products in random order when there are fewer than 190).
using Serialization, Random
for chain in ARGS
        N = countlines("data/pricing-prices/$chain.tsv"); chosen = N >= 190 ? shuffle(MersenneTwister(2026), 1:N)[1:90] : Int[]
        thirty = shuffle(MersenneTwister(30), setdiff(1:N, chosen))[1:min(100, N - length(chosen))]
        serialize("temp/bidding/out/hundred-$chain.jls", (; thirty)); println(chain, " ", N, " products, ", length(thirty), " in the list")
end
