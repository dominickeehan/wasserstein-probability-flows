# WPF11 with λ[t] = λ times a multiplier set when the price changes and never revised. It uses only what is known at that moment. λ is tuned per product as for the constant λ. ARGS are the supermarket, the products and the rules.
using Serialization, Printf, Statistics, LinearAlgebra
BLAS.set_num_threads(1); include("refine-functions.jl")
chain = ARGS[1]; products = eval(Meta.parse(ARGS[2])); rules = String.(split(ARGS[3], ",")); r = get(ENV, "SRC", "") == "new" ? (o = deserialize("temp/bidding/out/lambda-fresh/$chain.jls"); (; o.prices, o.typical, o.costs, W = size(o.prices, 1), first_week = size(o.prices, 1) - size(o.best, 2) + 1, best = [o.best[:, :, 1]])) : deserialize("temp/bidding/out/price-grids/$chain.jls"); H = size(r.best[1], 2); cost(a, s) = r.costs[s] * r.typical[a]; grid = collect(logrange(1, 1e3, 30))
changed = [r.prices[t, a] != r.prices[t - 1, a] for t in 2:r.W, a in axes(r.prices, 2)]; share = [0.0; vec(mean(changed, dims = 2))]; usual = [t < 3 ? 0.05 : max(mean(share[2:(t - 1)]), 0.01) for t in 1:r.W]
function multiplier(rule, p, t, typical)

        Δ = p[t] - p[t - 1]; year = view(p, max(1, t - 52):(t - 1)); high = p[t] > maximum(year) + 1e-9
        rule == "up3" && return Δ > 0 ? 1 / 3 : 1.0
        rule == "up2" && return Δ > 0 ? 1 / 2 : 1.0
        rule == "up10" && return Δ > 0 ? 1 / 10 : 1.0
        rule == "down3" && return Δ < 0 ? 3.0 : 1.0
        rule == "down10" && return Δ < 0 ? 10.0 : 1.0
        rule == "high10" && return high ? 0.1 : 1.0
        rule == "high100" && return high ? 0.01 : 1.0
        rule == "size" && return clamp(5 * abs(Δ) / typical, 0.01, 100)
        rule == "inverse" && return clamp(0.2 * typical / abs(Δ), 0.01, 100)
        rule == "chain" && return clamp(usual[t] / max(share[t], 1e-3), 0.1, 10)
        rule == "smallrise" && return Δ > 0 && Δ <= 0.15 * typical ? 0.1 : 1.0
        # General settings. The last x weeks have θ times λ and older ones have λ, or the multiplier grows or shrinks smoothly with the age of the week.
        age = length(p) - t
        startswith(rule, "last") && ((x, θ) = parse.(Float64, split(rule[5:end], "x")); return age < x ? θ : 1.0)
        rule == "oldsmaller" && return 1 / (1 + age / 13)
        rule == "oldlarger" && return 1 + age / 13
        error(rule)
end
P = zeros(Float32, length(products), H, 30, 3, length(rules)); failures[] = 0; started = time(); order = sort(vec([(i, d) for i in eachindex(products), d in 1:H]); by = q -> -q[2])
Threads.@threads :greedy for (i, d) in order
        a = products[i]; T = r.first_week + d - 2; p = r.prices[1:T, a]; v, n, st = price_runs(p); w = zeros(T); y = r.prices[T + 1, a]; seen = Dict{Vector{Float64}, NTuple{3, Float64}}()
        for (q, rule) in enumerate(rules); m = [multiplier(rule, p, t, r.typical[a]) for t in st[2:end]]; for k in 1:30
                g = get!(seen, grid[k] .* m) do; w .= 0; w[st] .= varying_WPF(v, n, grid[k] / r.typical[a] .* m)[1]; ntuple(s -> (z = best_price(p, w, cost(a, s)); z <= y + 1e-9 ? z - cost(a, s) : 0.0), 3); end
                for s in 1:3; P[i, d, k, s, q] = g[s]; end; end; end
end
println(chain, ", ", length(products), " products, ", round(Int, time() - started), " s, failed ", failures[]); serialize("temp/bidding/out/lambda-state/$chain$(get(ENV, "TAG", "")).jls", (; products, rules, P)); flush(stdout)
