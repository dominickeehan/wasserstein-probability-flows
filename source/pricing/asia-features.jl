using Serialization, Printf, Statistics

# Features of the price series of the products of draw-300.jl at every supermarket, next to the score gap
# of WPF11 against smoothing, to see why WPF11 loses at the Asian supermarkets.
#       julia source/pricing/asia-features.jl
folder = "temp/bidding/out/every-product-fast"
chains = ["coles", "woolworths", "billa", "hofer", "spar", "sparSi", "kaufland", "konzum", "lidl", "galleria", "loblaws", "metro", "nofrills", "saveonfoods", "tandt", "voila", "walmart", "walmartus", "aeon", "jasons", "parknshop", "watsons", "wellcome", "econsave", "mydin"]
s = 2

# Features of one series p of W weeks. Price changes per week, distinct prices, share of changes to a
# price seen before, weeks since that price was last seen, price levels in each 13 weeks, relative
# drift from the first to the last quarter, spread, and share of weeks at the most common price.
function features(p)

        W = length(p); q = round.(p, digits = 2)
        changes = findall(t -> q[t] != q[t - 1], 2:W) .+ 1
        back, ages = 0, Int[]
        for t in changes
                k = findlast(==(q[t]), q[1:(t - 1)])
                if k !== nothing; back += 1; push!(ages, t - k); end
        end
        counts = Dict(x => count(==(x), q) for x in unique(q))
        quarter = max(1, div(W, 4))
        return (changes = length(changes) / (W - 1), levels = length(counts), back = isempty(changes) ? NaN : back / length(changes),
                age = isempty(ages) ? NaN : median(ages), levels13 = mean(length(unique(q[t:min(t + 12, W)])) for t in 1:13:W),
                drift = median(p[(end - quarter + 1):end]) / median(p[1:quarter]) - 1, spread = (quantile(p, 0.9) - quantile(p, 0.1)) / median(p),
                mode = maximum(values(counts)) / W)
end



names = (:changes, :levels, :back, :age, :levels13, :drift, :spread, :mode)
@printf("%-12s %4s %6s %6s | %7s %6s %6s %5s %8s %6s %6s %5s | %6s %6s %6s %6s\n", "", "W", "gap", "share", "changes", "levels", "back", "age", "lev/13wk", "drift", "spread", "mode",
        "λ=0", "λ=∞", "s=1", "s=0")
for c in chains

        files = filter(f -> startswith(f, "$c-draw-") && endswith(f, "-noWPF22.jls"), readdir(folder))
        blocks = sort([deserialize("$folder/$f") for f in files], by = b -> first(b.chosen))
        joined(f) = reduce(vcat, [Float64.(f(b)) for b in blocks])
        C, E = joined(b -> b.clairvoyant)[:, :, s], joined(b -> b.equal)[:, :, s]
        smooth, wpf = joined(b -> b.tuned["smoothing"])[:, :, s], joined(b -> b.tuned["WPF11"])[:, :, s]
        gap = 100 * (sum(C .- wpf) - sum(C .- smooth)) / sum(C .- E)
        share = count(vec(sum(wpf .- smooth, dims = 2)) .< -1e-6) / size(C, 1)

        # Price series of the products over the last W weeks.
        lines = readlines("data/pricing-prices/$c.tsv")
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
        W = minimum(length, list)
        chosen = reduce(vcat, [b.chosen for b in blocks])
        F = [features(list[i][(end - W + 1):end]) for i in chosen]
        m = [median(filter(!isnan, [getfield(f, n) for f in F])) for n in names]

        # Tuned WPF11 penalty and smoothing share at the extremes, as shares of product-weeks.
        cw, cs = joined(b -> b.choice["WPF11"])[:, :, s], joined(b -> b.choice["smoothing"])[:, :, s]
        @printf("%-12s %4d %+6.1f %6.2f | %7.3f %6.0f %6.2f %5.0f %8.2f %+6.2f %6.2f %5.2f | %6.2f %6.2f %6.2f %6.2f\n", c, W, gap, share, m..., mean(cw .== 1), mean(cw .== 32), mean(cs .== 1), mean(cs .== 31))

end
