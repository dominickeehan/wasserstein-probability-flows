using Serialization, Printf, Statistics

# WPF11 against smoothing at the Asian supermarkets with all their weeks and with only the last 128
# (every-product-fast.jl CHAIN a:b draw noWPF22 128), scored on the same last 64 test weeks. Each run
# keeps its own unit costs and SAA (equal weights = 100).
#       julia source/pricing/asia-truncated.jl
folder = "temp/bidding/out/every-product-fast"
names = ["previous", "window", "smoothing", "similar", "DLBA W1", "WPF11"]
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = length(p) < 3 || std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))

function scores(c, suffix, s)

        files = filter(f -> startswith(f, "$c-draw-") && endswith(f, "-noWPF22$suffix.jls"), readdir(folder))
        blocks = sort([deserialize("$folder/$f") for f in files], by = b -> first(b.chosen))
        last64(x) = x[:, (end - 63):end, s]
        joined(f) = reduce(vcat, [last64(Float64.(f(b))) for b in blocks])
        C, E = joined(b -> b.clairvoyant), joined(b -> b.equal)
        M = [joined(b -> m == "previous" ? b.previous : b.tuned[m]) for m in names]
        d = M[3] .- M[6]
        return [100 * sum(C .- m) / sum(C .- E) for m in M], (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))
end

for (s, cost) in enumerate([0.3, 0.5, 0.7])

        @printf("\ncost %.1f, last 64 weeks  %s | t smoothing - WPF11 (weeks/products)\n", cost, join([lpad(m, 9) for m in names], ""))
        for c in ["aeon", "jasons", "parknshop", "watsons", "wellcome", "econsave", "mydin"], (label, suffix) in (("all weeks", ""), ("128 weeks", "-W128"))
                x, t = scores(c, suffix, s)
                @printf("%-10s %-10s %s | %5.1f/%5.1f\n", c, label, join([@sprintf("%9.1f", v) for v in x]), t...)
        end
end
