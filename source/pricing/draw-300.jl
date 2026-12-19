using Random, Serialization, Printf

# 300 random products of every supermarket (all of them where there are fewer), as lines of its price
# file, saved in out/draw-300.jls for every-product-fast.jl with kind draw. Also splits each draw into
# blocks of about four minutes without WPF22 and writes them to draw-300-jobs.txt, longest first. Run:
#       julia source/pricing/draw-300.jl
#       xargs -P 8 -L 1 bash -c 'julia --startup-file=no --threads=1 source/pricing/every-product-fast.jl $0 $1:$2 draw noWPF22' < temp/bidding/draw-300-jobs.txt
#       julia source/pricing/every-product-score.jl draw every-product-fast
chains = ["woolworths", "coles", "hofer", "sparSi", "billa", "spar", "konzum", "lidl", "kaufland", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "walmartus", "aeon", "watsons", "parknshop", "jasons", "wellcome", "econsave", "mydin"]
Random.seed!(20261219)

# Seconds of one product without WPF22 on one laptop core with W weeks, from every-product-fast.jl at
# Konzum (W = 80, 0.10 s), Loblaws (128, 0.31 s), Billa (184, 0.74 s) and ParknShop (330, 4.0 s).
seconds(W) = 0.10 * (W / 80)^2.6
budget = 240



draw = Dict{String, Vector{Int}}()
jobs = Tuple{Float64, String}[]
for chain in chains

        lengths = [length(split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$chain.tsv")]
        N, W = length(lengths), minimum(lengths)
        draw[chain] = sort(randperm(N)[1:min(300, N)])
        n = length(draw[chain])
        blocks = max(1, ceil(Int, n * seconds(W) / budget))
        edges = round.(Int, range(0, n, blocks + 1))
        for b in 1:blocks; push!(jobs, (n * seconds(W) / blocks, "$chain $(edges[b] + 1) $(edges[b + 1])")); end
        @printf("%-12s %3d of %5d products, %3d weeks, %2d blocks\n", chain, n, N, W, blocks)

end
serialize("temp/bidding/out/draw-300.jls", draw)
sort!(jobs, by = first, rev = true)
write("temp/bidding/draw-300-jobs.txt", join(last.(jobs), "\n") * "\n")
@printf("%d products, %d blocks, %.1f core hours\n", sum(length, values(draw)), length(jobs), sum(first, jobs) / 3600)
