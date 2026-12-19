using Serialization, Statistics, Printf
# Splits WPF11 minus smoothing (profit lost as a share of the clairvoyant's profit, in points) by
# features of each product measured only on the weeks before its first scored price.
# Groups: regular-price changes a year, distinct prices. julia product-split.jl COST NAME=DUMP=WEEKS...
cost = parse(Float64, ARGS[1]); rows = []
for a in ARGS[2:end]
        name, file, weeks = split(a, '='); B = parse(Int, weeks)
        for (n, s, r) in deserialize("temp/bidding/dumps/$file.jls")[cost]
                (r["SAA all"] > 1e-9 && r["clairvoyant"] > 1e-9) || continue
                x = s[1:min(B, end)]
                regular = [maximum(x[max(1, t - 3):t]) for t in 4:length(x)]
                push!(rows, (; chain = name, changes = 52 * count(!=(0), diff(regular)) / length(regular), levels = length(unique(x)),
                             wpf2 = 100 * r["WPF22"] / r["clairvoyant"], wpf = 100 * r["WPF11"] / r["clairvoyant"], smo = 100 * r["smoothing"] / r["clairvoyant"], saa = 100 * r["SAA all"] / r["clairvoyant"]))
        end
end
function line(label, R)
        length(R) < 15 && return
        d = [r.wpf - r.smo for r in R]; e = [r.wpf2 - r.smo for r in R]
        @printf("  %-34s %5d products | smoothing %5.1f, WPF11 %5.1f, WPF22 %5.1f | t WPF11 %5.1f, WPF22 %5.1f\n", label, length(R), mean(r.smo for r in R), mean(r.wpf for r in R), mean(r.wpf2 for r in R), mean(d) / (std(d) / sqrt(length(d))), mean(e) / (std(e) / sqrt(length(e))))
end
cuts = [(0, 0.75), (0.75, 1.5), (1.5, 2.5), (2.5, 4), (4, 100)]
println("Pooled by regular-price changes a year"); for (a, b) in cuts; line("$a to $b", [r for r in rows if a <= r.changes < b]); end
println("Pooled by distinct prices"); for (a, b) in [(1, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 1000)]; line("$a to $b", [r for r in rows if a <= r.levels <= b]); end
for c in unique(r.chain for r in rows)
        println(c); R = [r for r in rows if r.chain == c]; line("all", R)
        for (a, b) in [(0, 1.5), (1.5, 3), (3, 100)]; line("regular changes $a to $b", [r for r in R if a <= r.changes < b]); end
end
println("Without Billa, by regular-price changes a year"); for (a, b) in cuts; line("$a to $b", [r for r in rows if r.chain != "Billa" && a <= r.changes < b]); end
println("The 12 chains added or losing, stable products only (under 1.5 changes a year)"); line("without Billa, Spar, Coles, Woolw.", [r for r in rows if !(r.chain in ("Billa", "Spar", "Coles", "Woolworths")) && r.changes < 1.5])
