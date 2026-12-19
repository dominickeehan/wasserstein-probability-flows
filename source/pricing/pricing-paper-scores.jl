using Serialization, Printf, Statistics, Random

# Scores of every method on the preliminary products of the 18 supermarkets of notes/pricing-subsection.tex,
# with standard errors, as LaTeX rows for the pricing table. Loads the products and profits as
# constant-all-25.jl does, and DLBA W1 from dlba-preliminary.jl.
source = read("source/pricing/constant-all-25.jl", String)
include_string(Main, source[1:(findfirst("data = [load(c)", source)[1] - 1)])
chains = ["coles", "woolworths", "billa", "hofer", "spar", "sparSi", "kaufland", "konzum", "lidl", "galleria", "loblaws", "metro", "nofrills", "saveonfoods", "tandt", "voila", "walmart", "walmartus"]
labels = ["Coles", "Woolworths", "Billa", "Hofer", "Spar Austria", "Spar Slovenia", "Kaufland", "Konzum", "Lidl", "Galleria", "Loblaws", "Metro", "No Frills", "Save-On-Foods", "T\\&T", "Voila", "Walmart Canada", "Walmart US"]
methods = ["last week", "window", "smooth", "similar", "DLBA W1", "WPF11"]



# Clairvoyant profit, equal-weight (SAA) profit and the tuned profit of every method for each product and
# test week, by supermarket and cost.
cells = Dict()
for c in chains

        J, best, B, Q = load(c)
        dlba = deserialize("temp/bidding/out/dlba-preliminary/$c.jls")
        for s in 1:3

                b = best[s][:, J]
                M = [B[s][1][:, J, 1], tune(B[s][1], J), tune(B[s][2], J), tune(Q[s], J), dlba.tuned[:, :, s], tune(B[s][3], J)]
                size(M[5]) == size(b) || error(c)
                cells[c, s] = (; lost = [b .- m for m in M], lost_SAA = b .- B[s][1][:, J, end])

        end
end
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



# Scores by supermarket, their means with standard errors, and WPF11 against each other method.
S = Dict(s => [score(cells[c, s].lost[m], cells[c, s].lost_SAA) for c in chains, m in eachindex(methods)] for s in 1:3)
for s in 1:3

        println("\ncost ", [0.3, 0.5, 0.7][s], "  ", join(methods, " / "))
        for (k, c) in enumerate(chains); println(rpad(c, 12), join([@sprintf("%7.1f", x) for x in S[s][k, :]])); end
        mean_boot = dropdims(mean(boot[s], dims = 2), dims = 2)
        println("mean        ", join([@sprintf("%7.1f", x) for x in mean(S[s], dims = 1)]))
        println("bootstrap se", join([@sprintf("%7.2f", x) for x in std(mean_boot, dims = 1)]))
        println("se over supermarkets", join([@sprintf("%7.2f", x) for x in std(S[s], dims = 1) ./ sqrt(length(chains))]))
        for m in 1:5

                tally = zeros(Int, 3)
                for c in chains

                        d = cells[c, s].lost[m] .- cells[c, s].lost[6]
                        d[abs.(d) .< 1e-4] .= 0
                        t = all(iszero, d) ? (0.0, 0.0) : (newey_west(-vec(sum(d, dims = 1))), t_products(-vec(sum(d, dims = 2))))
                        tally[maximum(t) <= -2 ? 1 : minimum(t) >= 2 ? 3 : 2] += 1

                end
                g = S[s][:, 6] .- S[s][:, m]; gb = mean_boot[:, 6] .- mean_boot[:, m]
                @printf("   WPF11 against %-9s ahead level behind %s, lower at %d higher at %d, mean gap %+.2f (t over supermarkets %.1f, bootstrap se %.2f)\n", methods[m], tally, count(g .< -0.05), count(g .> 0.05), mean(g), mean(g) / (std(g) / sqrt(length(g))), std(gb))

        end
end



# LaTeX rows, method-major with the three costs inside each method. Bold marks the lowest score at each cost.
cost_order = [(m, s) for m in eachindex(methods) for s in 1:3]
function row(label, values, lowest)

        return label * " & " * join([lowest[j] ? "\\textbf{$(@sprintf("%.1f", x))}" : @sprintf("%.1f", x) for (j, x) in enumerate(values)], " & ") * " \\\\"
end
println()
for (k, c) in enumerate(chains)

        values = [S[s][k, m] for (m, s) in cost_order]
        lowest = [round(S[s][k, m], digits = 1) == minimum(round.(S[s][k, :], digits = 1)) for (m, s) in cost_order]
        println(row(labels[k], values, lowest))

end
means = Dict(s => vec(mean(S[s], dims = 1)) for s in 1:3)
ses = Dict(s => vec(std(dropdims(mean(boot[s], dims = 2), dims = 2), dims = 1)) for s in 1:3)
println(row("Mean", [means[s][m] for (m, s) in cost_order], [round(means[s][m], digits = 1) == minimum(round.(means[s], digits = 1)) for (m, s) in cost_order]))
println("Standard error & " * join([@sprintf("(%.1f)", ses[s][m]) for (m, s) in cost_order], " & ") * " \\\\")



# Paired standard errors of the difference between each method's mean and that of WPF11, from the same
# bootstrap resamples, and the next best method at each cost.
differences = Dict(s => [std(vec(mean(boot[s][:, :, m], dims = 2) .- mean(boot[s][:, :, 6], dims = 2))) for m in eachindex(methods)] for s in 1:3)
println("Standard error of difference from WPF & " * join([m == 6 ? "" : @sprintf("(%.2f)", differences[s][m]) for (m, s) in cost_order], " & ") * " \\\\")
for s in 1:3

        m = argmin(means[s][1:5])
        @printf("cost %.1f: next best %s %.3f, WPF11 %.3f, difference %.3f, standard error %.3f, t %.1f\n", [0.3, 0.5, 0.7][s], methods[m], means[s][m], means[s][6], means[s][m] - means[s][6], differences[s][m], (means[s][m] - means[s][6]) / differences[s][m])

end

# Difference between the mean of each method and that of WPF11, and its t statistic.
println("Difference from WPF & " * join([m == 6 ? "" : @sprintf("%.1f", means[s][m] - means[s][6]) for (m, s) in cost_order], " & ") * " \\\\")
println("t statistic & " * join([m == 6 ? "" : @sprintf("%.1f", (means[s][m] - means[s][6]) / differences[s][m]) for (m, s) in cost_order], " & ") * " \\\\")
