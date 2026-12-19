include("wpf-helpers.jl"); include("counted-WPF.jl")
using Serialization, Statistics, Printf
runs_of(v) = (starts = [t for t in eachindex(v) if t == 1 || v[t] != v[t - 1]]; (v[starts], diff([starts; length(v) + 1])))
by_price(v, w) = Dict(p => sum(w[i] for i in eachindex(v) if v[i] == p) for p in unique(v))
worst, slow, fast, n = 0.0, 0.0, 0.0, 0
for f in ["temp/austria-prices/prices-billa-aa.jls", "temp/hong-kong-prices/prices-parknshop.jls", "temp/canada-prices/prices-metro.jls"], (name, s) in sort(collect(deserialize(f)), by = first)[1:6], T in (40, 110, 180)
        if T > length(s); continue; end
        v = s[1:T]; D = [abs(log(a) - log(b)) for a in v, b in v]; z = filter(>(1e-9), vec(D)); isempty(z) && continue
        D ./= median(z); u, c = runs_of(v); E = [abs(log(a) - log(b)) for a in u, b in u] ./ median(z)
        for λ in exp.(range(log(0.03), log(300), length = 10))
                global slow += @elapsed full = wpf_weights(D, λ); global fast += @elapsed short = run_weights(E, λ, Float64.(c))
                a, b = by_price(v, full), by_price(u, short); global worst = max(worst, maximum(abs(a[p] - b[p]) for p in keys(a))); global n += 1
        end
end
@printf("%d cases, largest difference in the weight on a price %.1e, %.1f s against %.1f s, %d failed\n", n, worst, slow, fast, failed_weights[])
