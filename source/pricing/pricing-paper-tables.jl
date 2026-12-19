using Dates, Printf, Statistics

# Prints the LaTeX rows of the supermarket table (from the price files of every-product.jl) and of the
# performance table (from the preliminary scores in out/constant-all-25.txt) for the pricing subsection.
# When the CX3 run is in, the performance rows should come from out/every-product-score.txt instead.



# Supermarkets of the paper (the Hong Kong and Malaysian ones are left out), with their price file,
# name, country and the last Saturday of their weekly prices.
chains = [("coles", "Coles", "Australia", Date(2026, 12, 5)),
          ("woolworths", "Woolworths", "Australia", Date(2026, 12, 5)),
          ("billa", "Billa", "Austria", Date(2026, 12, 12)),
          ("hofer", "Hofer", "Austria", Date(2025, 11, 1)),
          ("spar", "Spar Austria", "Austria", Date(2024, 12, 28)),
          ("sparSi", "Spar Slovenia", "Slovenia", Date(2025, 11, 8)),
          ("kaufland", "Kaufland", "Croatia", Date(2026, 12, 12)),
          ("konzum", "Konzum", "Croatia", Date(2026, 12, 12)),
          ("lidl", "Lidl", "Croatia", Date(2026, 12, 12)),
          ("galleria", "Galleria", "Canada", Date(2026, 12, 12)),
          ("loblaws", "Loblaws", "Canada", Date(2026, 12, 12)),
          ("metro", "Metro", "Canada", Date(2026, 12, 12)),
          ("nofrills", "No Frills", "Canada", Date(2026, 12, 12)),
          ("saveonfoods", "Save-On-Foods", "Canada", Date(2026, 12, 12)),
          ("tandt", "T\\&T", "Canada", Date(2026, 12, 12)),
          ("voila", "Voila", "Canada", Date(2026, 12, 12)),
          ("walmart", "Walmart Canada", "Canada", Date(2026, 12, 12)),
          ("walmartus", "Walmart US", "United States", Date(2016, 6, 18))]

# Each supermarket uses the last W weeks of its price file, with W its shortest series.
println("% Supermarket & Country & Time period & Products")
total = 0
for (file, name, country, last_week) in chains
        W = minimum(length(split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/$file.tsv"))
        N = countlines("data/pricing-prices/$file.tsv"); global total += N
        first_week = last_week - Week(W - 1)
        @printf("%s & %s & %s %d -- %s %d & \$%s\$ \\\\ %% %d weeks from %s\n", name, country, monthabbr(first_week), year(first_week), monthabbr(last_week), year(last_week),
                replace(string(N), r"(?<=\d)(?=(\d{3})+$)" => "{,}"), W, first_week)
end
println("% ", total, " products in all")



# Scores of windowing, smoothing and WPF11 at each cost, with equal weights at 100, and the t statistics
# of WPF11 against windowing and smoothing (over weeks / over products).
lines = readlines("temp/bidding/out/constant-all-25.txt")
blocks = [findfirst(startswith("cost $c "), lines) for c in ("0.3", "0.5", "0.7")]
row(b, file) = split(lines[findfirst(l -> startswith(l, file * " "), lines[(b + 1):end]) + b])
scores = [[parse.(Float64, row(b, file)[[3, 4, 6]]) for b in blocks] for (file, _...) in chains]
t(b, file, against) = (r = join(row(b, file), " "); m = match(Regex("$against (\\S+)/(\\S+)"), r); parse.(Float64, m.captures))

println("\n% Supermarket & windowing, then smoothing, then WPF, each at costs 0.3, 0.5 and 0.7, with the lowest score at each cost in bold")
bold(x, xs) = x <= minimum(xs) + 1e-9 ? @sprintf("\\textbf{%.1f}", x) : @sprintf("%.1f", x)
for (k, (file, name, _...)) in enumerate(chains)
        println(name, " & ", join([bold(scores[k][s][m], scores[k][s]) for m in 1:3 for s in 1:3], " & "), " \\\\")
end
means = [mean(scores[k][s][m] for k in eachindex(chains)) for s in 1:3, m in 1:3]
println("Mean & ", join([bold(means[s, m], means[s, :]) for m in 1:3 for s in 1:3], " & "), " \\\\")

# Supermarkets where WPF11 is clearly ahead, level or clearly behind (both t statistics at least 2 in
# size), and the mean gap over supermarkets with its t statistic.
for (against, m) in (("window", 1), ("smooth", 2)), (s, b) in enumerate(blocks)
        ts = [t(b, file, against) for (file, _...) in chains]
        gaps = [scores[k][s][3] - scores[k][s][m] for k in eachindex(chains)]
        @printf("%% cost %.1f against %s: ahead %d, level %d, behind %d, lower at %d, mean gap %+.2f (t %.1f)\n", [0.3, 0.5, 0.7][s], against, count(x -> maximum(x) <= -2, ts),
                count(x -> !(maximum(x) <= -2 || minimum(x) >= 2), ts), count(x -> minimum(x) >= 2, ts), count(<(0), gaps), mean(gaps), mean(gaps) / (std(gaps) / sqrt(length(gaps))))
end
