include("wpf-helpers.jl"); include("counted-WPF.jl")
using Serialization, Statistics, Printf, Random
# Solves the runs of many histories with the problem as it is and divided by the largest count, and lists failures.
runs_of(v) = (starts = [t for t in eachindex(v) if t == 1 || v[t] != v[t - 1]]; (v[starts], diff([starts; length(v) + 1])))
tries(f) = (for tol in (1e-10, 1e-8, 1e-6); e = try f(tol) catch; nothing end; isnothing(e) || return (e, tol); end; (nothing, NaN))
for c in ["hong-kong-prices/prices-parknshop", "austria-prices/prices-billa-aa", "austria-prices/prices-spar-oaa"]
        S = sort(collect(deserialize("temp/$c.jls")), by = first); n, plain, scaled, loose = 0, 0, 0, 0
        for (name, s) in S[1:min(40, end)], T in (105, 180, length(s)); T > length(s) && continue
                v = s[1:T]; D = [abs(log(a) - log(b)) for a in v, b in v]; z = filter(>(1e-9), vec(D)); isempty(z) && continue
                u, k = runs_of(v); E = [abs(log(a) - log(b)) for a in u, b in u] ./ median(z); m = maximum(k)
                for λ in exp.(range(log(0.03), log(300), length = 10))
                        n += 1
                        a, _ = tries(tol -> counted_WPF(E, λ, Float64.(k); tolerance = tol)); b, tol = tries(tol -> counted_WPF(E, λ / m, k ./ m; tolerance = tol))
                        plain += isnothing(a); scaled += isnothing(b); loose += !isnothing(b) && tol > 1e-9
                end
        end
        @printf("%s: %d solves, failures as it is %d, divided by the largest count %d (looser tolerance %d)\n", c, n, plain, scaled, loose)
end
