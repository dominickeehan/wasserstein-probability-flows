using Serialization, Printf, Statistics, Random

# Scores of every method on the 300 random products per supermarket of draw-300.jl (run by
# every-product-fast.jl without WPF22), with bootstrap t statistics, as LaTeX rows for the pricing table
# of notes/pricing-subsection.tex. Same table and bootstrap as pricing-paper-scores.jl. With asia, adds the
# five supermarkets in Hong Kong and two in Malaysia below the others, and the means are over all 25.
#       julia source/pricing/pricing-paper-scores-draw.jl [asia]
folder = "temp/bidding/out/every-product-fast"
chains = ["coles", "woolworths", "billa", "hofer", "spar", "sparSi", "kaufland", "konzum", "lidl", "galleria", "loblaws", "metro", "nofrills", "saveonfoods", "tandt", "voila", "walmart", "walmartus"]
labels = ["Coles", "Woolworths", "Billa", "Hofer", "Spar Austria", "Spar Slovenia", "Kaufland", "Konzum", "Lidl", "Galleria", "Loblaws", "Metro", "No Frills", "Save-On-Foods", "T\\&T", "Voila", "Walmart Canada", "Walmart US"]
if get(ARGS, 1, "") == "asia"
        append!(chains, ["aeon", "jasons", "parknshop", "watsons", "wellcome", "econsave", "mydin"])
        append!(labels, ["Aeon", "Jasons", "ParknShop", "Watsons", "Wellcome", "Econsave", "Mydin"])
end
methods = ["last week", "window", "smooth", "similar", "DLBA W1", "WPF11"]
keys = ["previous", "window", "smoothing", "similar", "DLBA W1", "WPF11"]

# Newey-West t statistic with 4 lags over weeks and t statistic over products, as in every-product-score.jl.
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = length(p) < 3 || std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))



# Profit lost to the clairvoyant by every method and by equal weights (SAA), products by test weeks, by
# supermarket and cost.
cells = Dict()
products = Dict()
for c in chains

        files = filter(f -> startswith(f, "$c-draw-") && endswith(f, "-noWPF22.jls"), readdir(folder))
        blocks = sort([deserialize("$folder/$f") for f in files], by = b -> first(b.chosen))
        joined(f) = reduce(vcat, [Float64.(f(b)) for b in blocks])
        C, E = joined(b -> b.clairvoyant), joined(b -> b.equal)
        M = [joined(b -> k == "previous" ? b.previous : b.tuned[k]) for k in keys]
        products[c] = size(C, 1)
        for s in 1:3; cells[c, s] = (; lost = [C[:, :, s] .- m[:, :, s] for m in M], lost_SAA = C[:, :, s] .- E[:, :, s]); end

end
println("products ", join(["$c $(products[c])" for c in chains], ", "), ", total ", sum(values(products)))
score(x, e) = 100 * sum(x) / sum(e)


# Bootstrap of the scores. Each resample draws the products and blocks of four consecutive test weeks
# with replacement, independently within each supermarket.
Random.seed!(1)
repetitions, block = 1000, 4
function resampled_scores(cell)

        N, H = size(cell.lost_SAA)
        u = zeros(N); for _ in 1:N; u[rand(1:N)] += 1; end
        v = zeros(H); while sum(v) < H; t = rand(1:(H - block + 1)); for h in t:min(t + block - 1, t + H - sum(v) - 1); v[Int(h)] += 1; end; end

        return [100 * (u' * x * v) / (u' * cell.lost_SAA * v) for x in cell.lost]
end
boot = Dict(s => zeros(repetitions, length(chains), length(methods)) for s in 1:3)
for s in 1:3, r in 1:repetitions, (k, c) in enumerate(chains); boot[s][r, k, :] .= resampled_scores(cells[c, s]); end



# Scores by supermarket, their means, and WPF11 against each other method.
S = Dict(s => [score(cells[c, s].lost[m], cells[c, s].lost_SAA) for c in chains, m in eachindex(methods)] for s in 1:3)
for s in 1:3

        println("\ncost ", [0.3, 0.5, 0.7][s], "  ", join(methods, " / "))
        for (k, c) in enumerate(chains); println(rpad(c, 12), join([@sprintf("%7.1f", x) for x in S[s][k, :]])); end
        mean_boot = dropdims(mean(boot[s], dims = 2), dims = 2)
        println("mean        ", join([@sprintf("%7.1f", x) for x in mean(S[s], dims = 1)]))
        for m in 1:5

                ahead, behind = String[], String[]
                for c in chains

                        d = cells[c, s].lost[m] .- cells[c, s].lost[6]
                        d[abs.(d) .< 1e-4] .= 0
                        t = all(iszero, d) ? (0.0, 0.0) : (newey_west(-vec(sum(d, dims = 1))), t_products(-vec(sum(d, dims = 2))))
                        if maximum(t) <= -2; push!(behind, c); elseif minimum(t) >= 2; push!(ahead, c); end

                end
                g = S[s][:, 6] .- S[s][:, m]
                @printf("   WPF11 against %-9s clearly ahead at %2d, clearly behind at %d %s, lower at %d higher at %d\n", methods[m], length(behind), length(ahead), ahead, count(g .< -0.05), count(g .> 0.05))

        end
end



# LaTeX rows, method-major with the three costs inside each method. Bold marks the lowest score at each cost.
cost_order = [(m, s) for m in eachindex(methods) for s in 1:3]
function row(label, values, lowest)

        return label * " & " * join([lowest[j] ? "\\textbf{$(@sprintf("%.1f", x))}" : @sprintf("%.1f", x) for (j, x) in enumerate(values)], " & ") * " \\\\"
end
println()
for (k, c) in enumerate(chains)

        if c == "aeon"; println("\\addlinespace"); end
        values = [S[s][k, m] for (m, s) in cost_order]
        lowest = [round(S[s][k, m], digits = 1) == minimum(round.(S[s][k, :], digits = 1)) for (m, s) in cost_order]
        println(row(labels[k], values, lowest))

end
means = Dict(s => vec(mean(S[s], dims = 1)) for s in 1:3)
println("\\addlinespace\n\\midrule\n\\addlinespace")
println(row("Mean", [means[s][m] for (m, s) in cost_order], [round(means[s][m], digits = 1) == minimum(round.(means[s], digits = 1)) for (m, s) in cost_order]))

# Difference between the mean of each method and that of WPF11, and its t statistic with the paired
# standard error from the same bootstrap resamples.
differences = Dict(s => [std(vec(mean(boot[s][:, :, m], dims = 2) .- mean(boot[s][:, :, 6], dims = 2))) for m in eachindex(methods)] for s in 1:3)
println("Gap to WPF\$_1^1\$ & " * join([m == 6 ? "" : @sprintf("%.1f", means[s][m] - means[s][6]) for (m, s) in cost_order], " & ") * " \\\\")
println("\$t\$ statistic & " * join([m == 6 ? "" : @sprintf("%.1f", (means[s][m] - means[s][6]) / differences[s][m]) for (m, s) in cost_order], " & ") * " \\\\")
