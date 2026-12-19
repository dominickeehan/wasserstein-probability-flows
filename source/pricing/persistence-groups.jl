using Serialization, Printf, Statistics
# WPF11 against smoothing in pricing (cost 0.5, 13-week hold) by how persistent a product's price is, measured as the correlation of its log price with
# the one 13 weeks before, and by price modes and distinct price levels. FIRST uses the first 104 weeks only (before most tests), otherwise the whole series.
source = read("source/pricing/modality-kde.jl", String); i = findfirst("function modes", source)[1]; include_string(Main, source[i:findnext("\nend", source, i)[end]])
D = "temp/bidding/dumps/"; chains = ["Billa" => "billa-1816", "Spar" => "spar-721", "Coles" => "coles-expand-hold13", "Woolworths" => "woolworths-expand-hold13", "Dominicks" => "dominicks-store", "Spar Slovenia" => "short-sparSi-expand-hold13", "Hofer" => "short-hofer-expand-hold13"]
function lag(p)
        x = log.(p); a, b = x[1:(end - 13)], x[14:end]
        return std(a) < 1e-9 || std(b) < 1e-9 ? NaN : cor(a, b)
end
rank(v) = (p = sortperm(v); q = zeros(length(v)); for (i, j) in enumerate(p); q[j] = i; end; [mean(q[v .== x]) for x in v]); spearman(x, y) = cor(rank(x), rank(y))
for first_weeks in (true, false)
        rows = []
        for (c, file) in chains, x in deserialize("$D$file.jls")[0.5]
                if get(x[3], "SAA all", 1.0) <= 1e-9 || x[3]["clairvoyant"] <= 1e-9; continue; end
                p = first_weeks ? x[2][1:min(104, end)] : x[2]; r = lag(p); if isnan(r); continue; end
                push!(rows, (; c, last = r, modes = modes(x[2], "prices"), levels = length(unique(x[2][1:min(117, end)])), w = x[3]["WPF11"] / x[3]["clairvoyant"], s = x[3]["smoothing"] / x[3]["clairvoyant"]))
        end
        println("\n", first_weeks ? "persistence in the first 104 weeks" : "persistence over the whole series")
        function cell(g)
                if length(g) < 8; return lpad("($(length(g)))", 22); end
                d = [r.w - r.s for r in g]
                return lpad(@sprintf("%.1f%% (%.1f, %d)", 100 * (sum(r.w for r in g) / sum(r.s for r in g) - 1), mean(d) / (std(d) / sqrt(length(d))), length(g)), 22)
        end
        edges = [-1.01, 0, 0.25, 0.5, 0.75, 1]; names = ["below 0", "0 to 0.25", "0.25 to 0.5", "0.5 to 0.75", "0.75 to 1"]
        println(rpad("", 15), " median last modes levels | ", join(lpad.(names, 22), " "))
        for set in [first.(chains)..., "all"]
                R = [r for r in rows if set == "all" || r.c == set]
                println(rpad(set, 15), @sprintf(" %10.2f %5.0f %6.0f | ", median(r.last for r in R), median(r.modes for r in R), median(r.levels for r in R)), join([cell([r for r in R if edges[k] < r.last <= edges[k + 1]]) for k in 1:5], " "), @sprintf("  Spearman last %5.2f modes %5.2f levels %5.2f", (spearman([Float64(getproperty(r, v)) for r in R], [r.w - r.s for r in R]) for v in (:last, :modes, :levels))...))
        end
        println("by distinct price levels")
        for set in [first.(chains)..., "all"]; R = [r for r in rows if set == "all" || r.c == set]; println(rpad(set, 15), join([cell([r for r in R if a <= r.levels <= b]) for (a, b) in ((1, 3), (4, 6), (7, 9), (10, 1000))], " ")); end
end
