using Serialization, Statistics, LinearAlgebra, Printf, Plots
include("refine-functions.jl")
include("ipopt-WPF.jl")
include("../plot-sizing.jl")

# Candidate example figures: for products where WPF11 beats windowing and smoothing, the decision week
# whose WPF11 weights are most spread over past weeks, plotted as prices and weights over time.
BLAS.set_num_threads(1)
WPF11_grid = collect(logrange(1, 1e3, 30))
function WPF11_weights(p, k, typical)

        T = length(p); if k == 1; return [t == T ? 1.0 : 0.0 for t in 1:T]; end; if k == 32; return fill(1 / T, T); end
        v, n, starts = price_runs(p)
        if length(v) == 1; return [t == T ? 1.0 : 0.0 for t in 1:T]; end
        D = [abs(v[a] - v[b]) for a in eachindex(v), b in eachindex(v)] .* (WPF11_grid[k - 1] / typical)
        m = maximum(n); e = nothing
        for ρ in (1e-10, 1e-7), tolerance in (1e-10, 1e-8, 1e-6)
                try; e = counted_WPF(D, 1 / m, n ./ m; tolerance = tolerance, ρ = ρ)[2]; e = max.(e, 0.0) ./ sum(max.(e, 0.0)); break; catch; end
        end
        if e === nothing; e = Ipopt_counted_WPF(D, 1 / m, n ./ m); end
        w = zeros(T); w[[starts[2:end] .- 1; T]] .= e

        return w
end

found = []
for chain in ARGS

        lines = readlines("data/pricing-prices/$chain.tsv")
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
        W = minimum(length, list); first_test = ceil(Int, 0.5W) + 1
        for r in deserialize("temp/bidding/out/example-scan-$chain.jls")

                (r.WPF11 < min(r.window, r.smooth) && 1 < r.k < 32) || continue
                prices = list[r.row][(end - W + 1):end]
                best = nothing
                for T in first_test:W

                        w = WPF11_weights(prices[1:T], r.k, r.typical); weeks = findall(>(0.02), w)
                        x = (; chain, r, T, prices = prices[1:T], w, n = length(weeks), back = T - minimum(weeks), effective = 1 / sum(abs2, w))
                        if x.n >= 3 && (best === nothing || x.effective * log(1 + x.back) > best.effective * log(1 + best.back)); best = x; end

                end
                best === nothing || push!(found, best)

        end
end

default(framestyle = :box, grid = true, gridalpha = 0.075, tick_direction = :in, fontfamily = "Computer Modern", guidefont = 12, tickfont = 10)
for (j, x) in enumerate(sort(found, by = x -> -x.effective * log(1 + x.back))[1:min(end, 6)])

        @printf("%d %s %s | scores window %.1f smooth %.1f WPF11 %.1f | week %d of %d, %d weeks weighted, earliest %d back, effective %.1f, λ p %.3g\n", j, x.chain, x.r.name, x.r.window, x.r.smooth, x.r.WPF11, x.T, length(x.prices), x.n, x.back, x.effective, WPF11_grid[x.r.k - 1])
        t = 1:x.T; on = findall(>(1e-6), x.w)
        upper = plot(t, x.prices, seriestype = :steppost, color = :black, label = nothing, ylabel = "Price (\$)", xlims = (0, x.T + 1), title = "$j. $(x.chain): $(first(x.r.name, 50))", titlefontsize = 9)
        lower = plot(t[on], 100 .* x.w[on], seriestype = :sticks, marker = :circle, markersize = 3, color = :black, label = nothing, xlabel = "Week", ylabel = "Probability (%)", xlims = (0, x.T + 1), ylims = (0, 1.1 * 100 * maximum(x.w)))
        savefig(plot(upper, lower, layout = (2, 1), size = (700, 560)), "temp/bidding/out/example-candidates/candidate-$j.png")

end
