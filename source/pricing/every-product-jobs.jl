using Printf

# Splits the products of every supermarket into blocks of about an hour on one core for the CX3 array of
# every-product.pbs and writes one line per subjob (supermarket, first and last line of its price
# file) to every-product-jobs.txt.
chains = ["woolworths", "coles", "hofer", "sparSi", "billa", "spar", "konzum", "lidl", "kaufland", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "walmartus", "aeon", "watsons", "parknshop", "jasons", "wellcome", "econsave", "mydin"]

# Seconds of one product and decision with T past weeks on one core, from the runs of every-product.jl
# on 30 products at Hofer and Woolworths. WPF22 on every week grows like T^2.8. All of Hofer took
# 27,000 seconds on one CX3 core with the old solver, as this predicts with factor 1. The Schur
# complement solver of interior-point-WPF-weights.jl takes 0.35 of the old time on WPF22 solves with
# 80 to 330 past weeks.
factor = 0.35
seconds(T) = 1.4 * (0.1 + factor * 0.33 * (T / 120)^2.8)

# Work of one subjob, an hour on one core.
budget = 3600



# Blocks of consecutive products with about the same work, as every product of a supermarket has the
# same decisions.
jobs = String[]
total = 0.0
for chain in chains

        lengths = [length(split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$chain.tsv")]
        N, W = length(lengths), minimum(lengths)
        first_week = ceil(Int, 0.25W) + 1
        work = N * sum(seconds(T) for T in (first_week - 1):(W - 1))
        blocks = max(1, ceil(Int, work / budget))
        edges = round.(Int, range(0, N, blocks + 1))
        for b in 1:blocks; push!(jobs, "$chain $(edges[b] + 1) $(edges[b + 1])"); end
        global total += work
        @printf("%-12s %6d products, %3d weeks, %6.1f core hours, %3d blocks\n", chain, N, W, work / 3600, blocks)

end
write("temp/bidding/every-product-jobs.txt", join(jobs, "\n") * "\n")
@printf("%d subjobs, %.0f core hours in all\n", length(jobs), total / 3600)
