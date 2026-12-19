using Serialization, Printf, Statistics
# One line per chain from the dumps of pooled-general.jl at one cost and hold: mean profit lost as
# a share of the clairvoyant's, equal weights on every earlier price = 100, with t over products.
# julia hold-table.jl HOLD COST
H, cost = ARGS[1], parse(Float64, ARGS[2])
order = ["billa", "spar", "coles", "woolworths", "slovenia", "hofer", "dominicks", "watsons", "aeon", "parknshop", "jasons", "loblaws", "nofrills", "metro", "walmart", "saveonfoods", "voila", "tandt", "galleria"]
@printf("hold %s weeks, cost %.1f\n%-12s %5s | %6s %6s %6s %6s %6s | t: WPF11-smo WPF22-smo WPF11-last smo-last\n", H, cost, "chain", "n", "last", "window", "smooth", "WPF11", "WPF22")
for c in order
        R = [r for (n, s, r) in deserialize("temp/bidding/dumps/h$H-$c.jls")[cost] if r["SAA all"] > 1e-9 && r["clairvoyant"] > 1e-9]
        base = mean(r["SAA all"] / r["clairvoyant"] for r in R)
        t(a, b) = (d = [(r[a] - r[b]) / r["clairvoyant"] for r in R]; mean(d) / (std(d) / sqrt(length(d))))
        @printf("%-12s %5d | %s | %6.1f %6.1f %6.1f %6.1f\n", c, length(R), join([@sprintf("%6.1f", 100 * mean(r[m] / r["clairvoyant"] for r in R) / base) for m in ["last", "windowing", "smoothing", "WPF11", "WPF22"]], " "), t("WPF11", "smoothing"), t("WPF22", "smoothing"), t("WPF11", "last"), t("smoothing", "last"))
end
