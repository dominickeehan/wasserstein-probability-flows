using Serialization, Printf, Statistics

# Compact table from the per-product profit lost saved by pooled-general.jl (DUMP). Per seller
# cost: mean score of every method (profit lost, SAA on every earlier price = 100), the profit
# lost by SAA on every earlier price as a share of the clairvoyant's profit, and t statistics
# across products of the difference in profit lost as a share of the clairvoyant's profit.
# The score is the mean over products of the profit lost as a share of the clairvoyant's profit,
# with SAA on every earlier price = 100, so that scores and t statistics rank methods alike. With
# RATIOS=1 it is the mean over products of each product's ratio to SAA instead.
# julia final-table.jl DUMP...
short = ["SAA" => "SAA 2y", "windowing" => "window", "smoothing" => "smooth", "WPF11" => "WPF11", "WPF22" => "WPF22", "last" => "last", "regular" => "rule"]
pairs_to_test = [("WPF11", "SAA"), ("WPF11", "windowing"), ("WPF11", "smoothing"), ("WPF22", "smoothing"), ("WPF11", "regular")]
for file in ARGS
        dump = deserialize(file)
        println(basename(file))
        @printf("  %-5s %7s", "cost", "SAA all"); for (m, s) in short; @printf(" %8s", s); end
        print("  | t:"); for (a, b) in pairs_to_test; @printf(" %s", replace(Dict(short)[a] * "/" * Dict(short)[b], " " => "")); end; println()
        for cost in sort(collect(keys(dump)))
                if cost < 0; continue; end
                rows = [r for (name, series, r) in dump[cost] if r["SAA all"] > 1e-9 && r["clairvoyant"] > 1e-9]
                t(a, b) = (d = [(r[a] - r[b]) / r["clairvoyant"] for r in rows]; mean(d) / (std(d) / sqrt(length(d))))
                @printf("  %-5.1f %6.1f%%", cost, 100 * mean(r["SAA all"] / r["clairvoyant"] for r in rows))
                base = mean(r["SAA all"] / r["clairvoyant"] for r in rows)
                for (m, s) in short; @printf(" %8.1f", get(ENV, "RATIOS", "") == "1" ? mean(100 * r[m] / r["SAA all"] for r in rows) : 100 * mean(r[m] / r["clairvoyant"] for r in rows) / base); end
                print("  |"); for (a, b) in pairs_to_test; @printf(" %6.1f", t(a, b)); end
                @printf("   (%d)\n", length(rows))
        end
end
