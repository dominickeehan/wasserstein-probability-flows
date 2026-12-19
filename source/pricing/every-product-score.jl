using Serialization, Printf, Statistics

# Scores of every method at every supermarket from the blocks of every-product.jl, with t statistics of
# WPF11 and WPF22 against every other method. Run once every subjob of every-product.pbs is done. KIND
# (optional) picks the blocks to read, rows by default or list for the checks on the hundred lists.
# FOLDER (optional) is the folder in out, every-product by default or every-product-fast for the blocks
# of every-product-fast.jl.
# julia every-product-score.jl [KIND] [FOLDER]
kind = get(ARGS, 1, "rows")
folder = "temp/bidding/out/" * get(ARGS, 2, "every-product")
chains = ["woolworths", "coles", "hofer", "sparSi", "billa", "spar", "konzum", "lidl", "kaufland", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "walmartus", "aeon", "watsons", "parknshop", "jasons", "wellcome", "econsave", "mydin"]
asian = ["aeon", "watsons", "parknshop", "jasons", "wellcome", "econsave", "mydin"]
names = ["previous", "window", "smoothing", "similar", "WPF11", "WPF22", "DLBA W1", "DLBA W2"]
costs = [0.3, 0.5, 0.7]

# Newey-West t statistic with 4 lags over weeks and t statistic over products, as in middle-score.jl.
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = length(p) < 3 || std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))



# Profits of every product and test week of each supermarket, joined over its blocks in the order of
# the products.
found = String[]
profits = Dict{String, Any}()
for chain in chains

        files = filter(f -> occursin(Regex("^$chain-$kind-\\d+-\\d+(-noWPF22)?\\.jls\$"), f), readdir(folder))
        if isempty(files); continue; end
        blocks = sort([deserialize("$folder/$f") for f in files], by = b -> first(b.chosen))
        chosen = reduce(vcat, [b.chosen for b in blocks])
        get_profit(b, m) = m == "previous" ? b.previous : b.tuned[m]
        profits[chain] = (clairvoyant = reduce(vcat, [b.clairvoyant for b in blocks]),
                          equal = reduce(vcat, [Float64.(b.equal) for b in blocks]),
                          methods = [reduce(vcat, [Float64.(get_profit(b, m)) for b in blocks]) for m in names])
        fallbacks = reduce(vcat, [b.fallbacks for b in blocks])
        @printf("%-12s %6d of %6d products (%d repeated), %3d test weeks, %5.1f wall hours in all, WPF solves by Ipopt %d, by the neighbouring λ %d\n",
                chain, length(unique(chosen)), countlines("data/pricing-prices/$chain.tsv"), length(chosen) - length(unique(chosen)), length(blocks[1].test),
                sum(b.seconds for b in blocks) / 3600, count(f -> f.how == :Ipopt, fallbacks), count(f -> f.how == :neither, fallbacks))
        push!(found, chain)

end

# Methods left out of the runs (noWPF22) have NaN profits and are not shown.
shown = [k for (k, m) in enumerate(names) if !all(c -> all(isnan, profits[c].methods[k]), found)]



# For each cost, the score of each method at each supermarket, 100 Σ (clairvoyant - method) /
# Σ (clairvoyant - equal weights), and t of other - WPF over weeks and products. Negative t means WPF
# earns more. WPF is ahead or behind when both t are at least 2 in size.
for (s, cost) in enumerate(costs)

        scores = zeros(length(found), length(names))
        t = Dict((w, o) => zeros(length(found), 2) for w in names[shown] for o in names)
        for (j, chain) in enumerate(found)

                r = profits[chain]
                C, E = r.clairvoyant[:, :, s], r.equal[:, :, s]
                for (k, m) in enumerate(names); scores[j, k] = 100 * sum(C .- r.methods[k][:, :, s]) / sum(C .- E); end
                for w in intersect(("WPF11", "WPF22"), names[shown]), (k, o) in enumerate(names)

                        d = r.methods[k][:, :, s] .- r.methods[findfirst(==(w), names)][:, :, s]
                        d[abs.(d) .< 1e-4] .= 0
                        if !all(iszero, d); t[(w, o)][j, :] = [newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))]; end

                end

        end

        # Scores and t of WPF11 and WPF22 against each method.
        println("\ncost ", cost, "\n", rpad("", 12), join([lpad(m, 10) for m in names[shown]]))
        for (j, chain) in enumerate(found); println(rpad(chain, 12), join([@sprintf("%10.1f", x) for x in scores[j, shown]])); end
        for (label, rows) in (("mean of all", 1:length(found)), ("mean not Asia", findall(c -> !(c in asian), found)))
                println(rpad(label, 12), join([@sprintf("%10.1f", x) for x in mean(scores[rows, shown], dims = 1)]), "  (", length(rows), " supermarkets)")
        end
        for w in intersect(("WPF11", "WPF22"), names[shown])

                println("\nt of other - $w over weeks/products")
                for (j, chain) in enumerate(found); println(rpad(chain, 12), join([lpad(@sprintf("%.1f/%.1f", t[(w, o)][j, :]...), 10) for o in names[shown]])); end
                for (label, rows) in (("all", 1:length(found)), ("not Asia", findall(c -> !(c in asian), found))), o in names[shown]

                        if o == w; continue; end
                        ahead = count(j -> maximum(t[(w, o)][j, :]) <= -2, rows)
                        behind = count(j -> minimum(t[(w, o)][j, :]) >= 2, rows)
                        gap = scores[rows, findfirst(==(w), names)] .- scores[rows, findfirst(==(o), names)]
                        @printf("   %s against %-9s (%-8s) ahead at %2d, level at %2d, behind at %2d, score gap %+.2f (t over supermarkets %.1f)\n",
                                w, o, label, ahead, length(rows) - ahead - behind, behind, mean(gap), length(rows) > 1 ? mean(gap) / (std(gap) / sqrt(length(rows))) : 0.0)

                end

        end

end
