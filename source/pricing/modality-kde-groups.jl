using Serialization, Printf, Statistics
# Profit lost by WPF11 against smoothing by the number of price modes (same count as modality-kde.jl), summed over products, for the chains where WPF11 wins, the others and all.
source = read("source/pricing/modality-kde.jl", String); i = findfirst("function modes", source)[1]; include_string(Main, source[i:findnext("\nend", source, i)[end]])
D = "temp/bidding/dumps/"; chains = ["Billa" => "billa-1816", "Spar" => "spar-721", "Coles" => "coles-expand-hold13", "Woolworths" => "woolworths-expand-hold13", "Dominicks" => "dominicks-store", "Spar Slovenia" => "short-sparSi-expand-hold13", "Hofer" => "short-hofer-expand-hold13"]
rows = [(c, modes(x[2], "prices"), x[3]["WPF11"] / x[3]["clairvoyant"], x[3]["smoothing"] / x[3]["clairvoyant"]) for (c, file) in chains for x in deserialize("$D$file.jls")[0.5] if get(x[3], "SAA all", 1.0) > 1e-9 && x[3]["clairvoyant"] > 1e-9]
for (label, set) in (("winning chains", first.(chains[1:4])), ("other chains", first.(chains[5:7])), ("all", first.(chains)), [(c, [c]) for c in first.(chains)]...)
        R = [r for r in rows if r[1] in set]; @printf("%-15s", label)
        for (a, b) in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 100))
                g = [r for r in R if a <= r[2] <= b]; if length(g) < 8; @printf(" | %28s", "($(length(g)))"); continue; end
                d = [r[3] - r[4] for r in g]; @printf(" | %d%s: %6.1f%% (t %5.1f, %4d)", a, b > a ? "+" : " ", 100 * (sum(r[3] for r in g) / sum(r[4] for r in g) - 1), mean(d) / (std(d) / sqrt(length(d))), length(g))
        end
        println()
end
