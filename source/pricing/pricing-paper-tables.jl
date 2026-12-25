using Dates, Printf

# Prints the LaTeX rows of the supermarket table from the price files of every-product.jl. The rows of
# the performance table come from pricing-paper-scores-draw.jl.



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
