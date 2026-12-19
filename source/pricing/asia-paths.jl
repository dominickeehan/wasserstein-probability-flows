using Serialization, Printf, Statistics
folder = "temp/bidding/out/every-product-fast"
s = 2
for c in ["econsave", "mydin", "parknshop", "coles"]
        files = filter(f -> startswith(f, "$c-draw-") && endswith(f, "-noWPF22.jls"), readdir(folder))
        blocks = sort([deserialize("$folder/$f") for f in files], by = b -> first(b.chosen))
        joined(f) = reduce(vcat, [Float64.(f(b)) for b in blocks])
        C, E = joined(b -> b.clairvoyant)[:, :, s], joined(b -> b.equal)[:, :, s]
        d = vec(sum(joined(b -> b.tuned["smoothing"])[:, :, s] .- joined(b -> b.tuned["WPF11"])[:, :, s], dims = 2))
        chosen = reduce(vcat, [b.chosen for b in blocks])
        lines = readlines("data/pricing-prices/$c.tsv"); W = blocks[1].W
        total = sum(C .- E)
        println("\n== $c: products with the largest WPF11 loss (share of chain's SAA lost, %)")
        for k in sortperm(d, rev = true)[1:4]
                name, p = split(lines[chosen[k]], '\t'); p = parse.(Float64, split(p))[(end - W + 1):end]
                runs = Tuple{Float64, Int}[]; for x in p; if !isempty(runs) && runs[end][1] == x; runs[end] = (x, runs[end][2] + 1); else; push!(runs, (x, 1)); end; end
                @printf("%s  loss %.2f  %s\n", name, 100 * d[k] / total, join(["$(x)×$n" for (x, n) in runs], " "))
        end
end
