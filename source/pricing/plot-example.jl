using Serialization, Printf, Statistics, Dates, Plots
include("report-functions.jl")

# Illustration of the pricing example for one product: the rival's weekly shelf price and the
# price set at each decision by SAA on every earlier price, smoothing and WPF11, each with the
# parameter shared by all products (chosen as in pooled-general.jl). Costs are COST times the
# median of the first N prices and the price is held 13 weeks. The series end on 12 December 2026.
# PRODUCT picks the product by rank of WPF11's gain over smoothing (1 = largest, default the
# median). julia plot-example.jl out.png FILE...
γ = parse(Float64, get(ENV, "COST", "0.5")); H = 13; rule = 1
runs = [deserialize(f) for f in ARGS[2:end]]
r1 = runs[1]
h = findfirst(==(H), r1.horizons)
s = findfirst(==(("seller", γ)), r1.cases)
products = [(n, v, r.N) for r in runs for (n, v) in r.results]
longest = maximum(length(v.series) for (n, v, N) in products)

# Parameter shared by all products at each calendar week.
function shared_picks(m)
        K = size(products[1][2].out[m], 2) + 1
        known = Dict{Int, Vector{Float64}}()
        for (n, v, N) in products
                P = hcat(v.out[m][:, :, s, rule, h], v.out["SAA"][:, 1, s, rule, h]) ./ median(v.series[1:N])
                offset = longest - length(v.series)
                for (d, t) in enumerate(v.decisions); known[offset + t + H - 1] = get(known, offset + t + H - 1, zeros(K)) .+ P[d, :]; end
        end
        weeks = sort(collect(keys(known)))
        totals = zeros(K); pick_at = Dict{Int, Int}(); next = 1
        for c in 1:(longest + 1)
                while next <= length(weeks) && weeks[next] < c; totals .+= known[weeks[next]]; next += 1; end
                pick_at[c] = next == 1 ? K : last_best(round.(totals, digits = 9))
        end
        return pick_at
end
picks = Dict(m => shared_picks(m) for m in ["smoothing", "WPF11"])
function chosen(v, m)
        offset = longest - length(v.series)
        K = size(v.out[m], 2) + 1
        return [(k = picks[m][offset + t]; k == K ? v.prices["SAA"][d, 1, s, rule] : v.prices[m][d, k, s, rule]) for (d, t) in enumerate(v.decisions)]
end
profit(v, x) = sum(mean((x[d] - γ * median(v.series[1:104])) * (x[d] <= v.series[t + j] * (1 + 1e-6)) for j in 0:(H - 1)) for (d, t) in enumerate(v.decisions) if d > warm)
gains = [(profit(v, chosen(v, "WPF11")) - profit(v, chosen(v, "smoothing"))) / sum(v.out["clairvoyant"][(warm + 1):end, 1, s, rule, h]) for (n, v, N) in products]
order = sortperm(gains, rev = true)
rank = parse(Int, get(ENV, "PRODUCT", string(length(order) ÷ 2)))
name, v, N = products[order[rank]]
@printf("%s: WPF11 gains %.1f%% of the clairvoyant's profit over smoothing (rank %d of %d, median gain %.1f%%)\n", name, 100 * gains[order[rank]], rank, length(order), 100 * median(gains))

date(t) = Date(2026, 12, 12) - Day(7 * (length(v.series) - t))
from = v.decisions[warm + 1] - 26
weeks = from:length(v.series)
default()
gr(size = (1100, 520), dpi = 150)
plt = plot(date.(weeks), v.series[weeks], seriestype = :steppost, color = :gray60, linewidth = 2.5, label = "rival's shelf price",
           xlabel = "", ylabel = "price (euro)", legend = :topleft, title = split(name, " | ")[1], titlefontsize = 11,
           left_margin = 6Plots.mm, bottom_margin = 4Plots.mm, foreground_color_legend = nothing, background_color_legend = RGBA(1, 1, 1, 0.8))
scored = (warm + 1):length(v.decisions)
for (m, label, colour, style) in [("SAA all", "SAA, all history", :black, :dot), ("smoothing", "smoothing", RGB(0.85, 0.37, 0.01), :solid), ("WPF11", "WPF11", RGB(0.0, 0.45, 0.70), :solid)]
        x = m == "SAA all" ? [v.prices[m][d, 1, s, rule] for d in scored] : chosen(v, m)[scored]
        plot!(plt, date.(v.decisions[scored]), x, seriestype = :steppost, color = colour, linestyle = style, linewidth = 1.8, label = label)
end
savefig(plt, ARGS[1])
