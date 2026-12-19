using Serialization, Statistics, LinearAlgebra, Printf, Plots

# Candidate example figures from the saved preliminary profits of constant-all-25.jl at cost 0.5 p: products
# where WPF11 beats windowing and smoothing, ranked by how many past weeks keep WPF11 weight at the end
# of the data and how far back the earliest of them is.
source = read("source/pricing/constant-all-25.jl", String)
include_string(Main, source[1:(findfirst("data = [load(c)", source)[1] - 1)])
include("ipopt-WPF.jl")
BLAS.set_num_threads(1)
WPF11_grid = collect(logrange(1, 1e3, 30))
best_one(v) = (g = findall(>=(maximum(v) - 1e-5), v); g[div(end + 1, 2)])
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
function prices_of(c)

        isfile("temp/bidding/out/price-grids/$c.jls") || (o = deserialize("temp/bidding/out/constant-more/$c.jls"); return o.prices, o.typical)
        r = deserialize("temp/bidding/out/price-grids/$c.jls"); prices, typical = r.prices, r.typical
        for f in ("temp/bidding/out/lambda-fresh/$c.jls", "temp/bidding/out/constant-more/$c.jls"); isfile(f) || continue; o = deserialize(f); prices = [prices o.prices]; typical = [typical; o.typical]; end

        return prices, typical
end

s = 2; found = []; L = ReentrantLock()
for c in ["coles", "woolworths", "billa", "hofer", "spar", "sparSi", "kaufland", "konzum", "lidl", "galleria", "loblaws", "metro", "nofrills", "saveonfoods", "tandt", "voila", "walmart", "walmartus"]

        J, best, B, Q = load(c); prices, typical = prices_of(c)
        b = best[s][:, J]; equal = B[s][1][:, J, end]; window, smooth, WPF = tune(B[s][1], J), tune(B[s][2], J), tune(B[s][3], J)
        score(x, i) = 100 * sum(b[i, :] .- x[i, :]) / sum(b[i, :] .- equal[i, :])
        Threads.@threads for i in axes(b, 1)

                scores = (score(window, i), score(smooth, i), score(WPF, i))
                (scores[3] < min(scores[1], scores[2]) && scores[3] < 100) || continue
                k = best_one(vec(sum(B[s][3][i, :, :], dims = 1)))
                1 < k < 32 || continue
                for T in (size(prices, 1) - length(J) + 1):size(prices, 1)

                        w = WPF11_weights(prices[1:T, i], k, typical[i]); weeks = findall(>(0.02), w)
                        lock(L) do; push!(found, (; c, i, T, scores, k, prices = prices[1:T, i], w, n = length(weeks), back = T - minimum(weeks))); end

                end

        end

end
println(length(unique((x.c, x.i) for x in found)), " products where WPF11 beats windowing, smoothing and SAA")
default(framestyle = :box, grid = true, gridalpha = 0.075, tick_direction = :in, fontfamily = "Computer Modern", guidefont = 12, tickfont = 10)
ranked = sort([x for x in found if x.back >= 10 && x.n >= 4], by = x -> -x.n * log(x.back)); picks = []
for x in ranked; any(y -> (y.c, y.i) == (x.c, x.i), picks) || push!(picks, x); length(picks) == 8 && break; end
for (j, x) in enumerate(picks)

        @printf("%d %s product %d | scores window %.1f smooth %.1f WPF11 %.1f | week %d, %d weeks weighted, earliest %d back of %d, λ p %.3g\n", j, x.c, x.i, x.scores..., x.T, x.n, x.back, length(x.w), WPF11_grid[x.k - 1])
        t = 1:length(x.w); on = findall(>(1e-6), x.w)
        upper = plot(t, x.prices, seriestype = :steppost, color = :black, label = nothing, ylabel = "Price", xlims = (0, length(t) + 1), title = "$j. $(x.c), WPF $(round(x.scores[3], digits = 1)) vs smoothing $(round(x.scores[2], digits = 1))", titlefontsize = 9)
        lower = plot(t[on], 100 .* x.w[on], seriestype = :sticks, marker = :circle, markersize = 3, color = :black, label = nothing, xlabel = "Week", ylabel = "Probability (%)", xlims = (0, length(t) + 1), ylims = (0, 1.1 * 100 * maximum(x.w)))
        savefig(plot(upper, lower, layout = (2, 1), size = (700, 560)), "temp/bidding/out/example-candidates/candidate-$j.png")

end
serialize("temp/bidding/out/example-candidates/picks.jls", picks)
