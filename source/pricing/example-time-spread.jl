using Serialization, Statistics, LinearAlgebra, Printf
include("refine-functions.jl")
include("ipopt-WPF.jl")

# Spread over past weeks of the WPF11 weights at the end of the data, for the products of
# example-scan.jl where WPF11 beats windowing and smoothing. Ranks the candidates for the example
# figure of notes/pricing-subsection.tex. ARGS are the supermarkets.
BLAS.set_num_threads(1)
WPF11_grid = collect(logrange(1, 1e3, 30))

# WPF11 weights of every week, as in pricing-example.jl.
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



# Weeks with weight above 1%, how far back the earliest of them is, and the effective number of weeks.
for chain in ARGS

        lines = readlines("data/pricing-prices/$chain.tsv")
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
        W = minimum(length, list)
        candidates = [r for r in deserialize("temp/bidding/out/example-scan-$chain.jls") if r.WPF11 < min(r.window, r.smooth) && 1 < r.k < 32]
        spread = Vector{Any}(undef, length(candidates))
        Threads.@threads for j in eachindex(candidates)

                r = candidates[j]
                prices = list[r.row][(end - W + 1):end]
                w = WPF11_weights(prices, r.k, r.typical)
                weeks = findall(>(0.01), w)
                spread[j] = (; r, weeks = length(weeks), back = W - minimum(weeks), effective = 1 / sum(abs2, w), largest = maximum(w))

        end
        println("\n", chain, ", W = ", W, ", ", length(candidates), " products where WPF11 beats windowing and smoothing")
        for x in sort(spread, by = x -> -x.effective)[1:min(end, 15)]
                @printf("%-8s %-55s scores %5.1f %5.1f %5.1f | weeks %2d, earliest %3d weeks back, effective %.1f, largest %.2f, λ p %.3g | prices %s\n", split(x.r.name)[1], first(join(split(x.r.name)[2:end], " "), 55), x.r.window, x.r.smooth, x.r.WPF11, x.weeks, x.back, x.effective, x.largest, WPF11_grid[x.r.k - 1], join(x.r.levels, " "))
        end

end
