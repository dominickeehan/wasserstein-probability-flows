using Printf

# Splits the products of every supermarket into blocks of about ten minutes for every-product-fast.jl on
# the laptop and writes one line per block (supermarket, first and last line of its price file) to
# every-product-laptop-jobs.txt, longest blocks first. every-product-laptop.sh runs them.
chains = ["woolworths", "coles", "hofer", "sparSi", "billa", "spar", "konzum", "lidl", "kaufland", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "walmartus", "aeon", "watsons", "parknshop", "jasons", "wellcome", "econsave", "mydin"]

# Seconds of one product on one laptop core with W weeks, from every-product-fast.jl on 5 to 60 products
# at Konzum (W = 80, 0.38 s), Loblaws (128, 1.2 s), Billa (184, 3.1 s) and ParknShop (330, 14 s).
seconds(W) = 0.38 * (W / 80)^2.55

# Work of one block.
budget = 600



jobs = Tuple{Float64, String}[]
total = 0.0
for chain in chains

        lengths = [length(split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$chain.tsv")]
        N, W = length(lengths), minimum(lengths)
        work = N * seconds(W)
        blocks = max(1, ceil(Int, work / budget))
        edges = round.(Int, range(0, N, blocks + 1))
        for b in 1:blocks; push!(jobs, (work / blocks, "$chain $(edges[b] + 1) $(edges[b + 1])")); end
        global total += work
        @printf("%-12s %6d products, %3d weeks, %5.1f core hours, %3d blocks\n", chain, N, W, work / 3600, blocks)

end
sort!(jobs, by = first, rev = true)
write("temp/bidding/every-product-laptop-jobs.txt", join(last.(jobs), "\n") * "\n")
@printf("%d blocks, %.0f core hours in all, %.1f hours on 12 processes\n", length(jobs), total / 3600, total / 3600 / 12)
