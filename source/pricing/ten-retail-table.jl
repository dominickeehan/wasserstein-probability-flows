using Serialization, Printf, Statistics

# Pricing table for ten data sets from different parts of retail, in the format of the pricing table of
# pricing-paper-scores-draw.jl, from the saved runs of every-product-fast.jl, WPF22-draw.jl and, for
# petrol, DLBA-W1-draw.jl. A score is the profit lost to the clairvoyant as a percentage of that lost by
# SAA, so lower is better. The kinds are draw (300 random products), rows (lines of the price file) and
# sample (1,500 random products, taken from the runs on every line). Prints the scores, both WPFs against
# the five other methods, WPF11 on every product of the first six data sets, and the LaTeX rows.
#       julia source/pricing/ten-retail-table.jl
folder = "temp/bidding/out/every-product-fast"
sources = [("kaufland", "sample", "Kaufland"),
           ("lidl", "rows", "Lidl"),
           ("ntlHr", "sample", "NTL"),
           ("billa", "sample", "Billa"),
           ("voila", "sample", "Voila"),
           ("sparSi", "sample", "Spar"),
           ("mueller", "rows", "M\\\"uller"),
           ("gogMore", "rows", "GOG"),
           ("pilulka", "draw", "Pilulka"),
           ("fuelwatch182", "draw", "FuelWatch")]
every = [(c, "every", label) for (c, _, label) in sources[1:6]]
methods = ["last week", "window", "smooth", "similar", "DLBA W1", "WPF11", "WPF22"]
keys = ["previous", "window", "smoothing", "similar", "DLBA W1", "WPF11"]

# Newey-West t statistic with 4 lags over weeks and t statistic over products, as in every-product-score.jl.
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = length(p) < 3 || std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))
score(x, e) = 100 * sum(x) / sum(e)

# Profits of a method saved apart, for the products chosen.
function matched(from, start, chosen)

        runs = [deserialize("$from/$f") for f in readdir(from) if occursin(Regex("^$start-\\d+-\\d+\\.jls\$"), f)]
        found = reduce(vcat, [r.chosen for r in runs])

        return reduce(vcat, [Float64.(r.tuned) for r in runs])[[findfirst(==(i), found) for i in chosen], :, :]
end



# Profit lost to the clairvoyant by every method and by SAA, products by test weeks, for each data set and cost.
# WPF22 was not run on every product.
cells = Dict()
for (c, kind, label) in [sources; every]

        saved = kind == "draw" ? "draw" : "rows"
        files = filter(f -> occursin(Regex("^$c-$saved-\\d+-\\d+-noWPF22\\.jls\$"), f), readdir(folder))
        blocks = [deserialize("$folder/$f") for f in files]
        chosen = reduce(vcat, [b.chosen for b in blocks])
        @assert allunique(chosen)
        joined(f) = reduce(vcat, [Float64.(f(b)) for b in blocks])
        C, E = joined(b -> b.clairvoyant), joined(b -> b.equal)
        M = [joined(b -> k == "previous" ? b.previous : b.tuned[k]) for k in keys]
        if c == "fuelwatch182"; M[5] = matched("temp/bidding/out/DLBA-W1", "$c-$kind", chosen); end
        if kind == "sample"

                sampled = deserialize("temp/bidding/out/WPF22/$c-sample-1-1500.jls").chosen
                keep = [findfirst(==(i), chosen) for i in sampled]
                chosen, C, E, M = sampled, C[keep, :, :], E[keep, :, :], [m[keep, :, :] for m in M]

        end
        if kind != "every"; push!(M, matched("temp/bidding/out/WPF22", "$c-$kind", chosen)); end
        @assert !any(m -> any(isnan, m), M)
        @printf("%-13s %-7s %5d products, %3d periods, %3d in the test\n", c, kind, size(C, 1), blocks[1].W, size(C, 2))
        for s in 1:3; cells[c, kind, s] = (; lost = [C[:, :, s] .- m[:, :, s] for m in M], lost_SAA = C[:, :, s] .- E[:, :, s]); end

end
scores(c, s) = [score(lost, cells[c..., s].lost_SAA) for lost in cells[c..., s].lost]

# t over weeks and over products of method a against method b. Positive t means a loses less.
function t_pair(c, s, a, b); d = cells[c..., s].lost[b] .- cells[c..., s].lost[a]; return newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))); end



# Bold marks the lowest score of the five other methods when it is clearly ahead of both WPFs and of the
# next lowest, and either WPF when it is clearly ahead of the lowest of the five other methods. Clearly
# ahead means that both t statistics are at least 2.
clear(c, s, a, b) = minimum(t_pair(c, s, a, b)) >= 2
function bold(c, s)

        S = scores(c, s)
        a, b = sortperm(S[1:5])[1:2]
        won = [w for w in 6:length(S) if clear(c, s, w, a)]

        return isempty(won) ? (all(m -> clear(c, s, a, m), [b; 6:length(S)]) ? [a] : Int[]) : won
end

for (title, list) in (("ten data sets", sources), ("every product", every))

        for s in 1:3

                println("\n", title, ", cost ", [0.3, 0.5, 0.7][s], "\n", rpad("", 13), join([lpad(m, 10) for m in methods]), "    t (weeks/products) of WPF11, then WPF22, against the lowest of the first five")
                for (chain, kind, _) in list

                        c = (chain, kind)
                        S, B = scores(c, s), bold(c, s)
                        best = argmin(S[1:5])
                        println(rpad(chain, 13), join([lpad(@sprintf("%.1f", S[m]) * (m in B ? "*" : " "), 10) for m in eachindex(S)]), "    ", rpad(methods[best], 10), join([@sprintf("%5.1f/%-6.1f", t_pair(c, s, w, best)...) for w in 6:length(S)]))

                end

        end

end
for (title, list) in (("ten data sets", sources), ("every product", every))

        marks = [bold((c, kind), s) for (c, kind, _) in list, s in 1:3]
        println("\n", title, ", cells of ", length(marks), " in bold: ", join(["$(methods[m]) $(count(b -> m in b, marks))" for m in eachindex(methods)], ", "), ", either WPF ", count(b -> any(>=(6), b), marks), ", none ", count(isempty, marks))

end



# LaTeX rows, method-major with the three costs inside each method.
println()
for (c, kind, label) in sources

        entries = [(x = @sprintf("%.1f", scores((c, kind), s)[m]); m in bold((c, kind), s) ? "\\textbf{$x}" : x) for m in eachindex(methods) for s in 1:3]
        println(label, " & ", join(entries, " & "), " \\\\")

end
