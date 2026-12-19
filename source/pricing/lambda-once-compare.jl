# The versions frozen after 13 weeks, tuned on all past weeks or on the last 52, against smoothing and windowing at 18 supermarkets, and how much their λ[t] really vary over the test weeks.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); chains = ["woolworths", "coles", "hofer", "sparSi", "billa", "spar", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "aeon", "watsons", "jasons", "parknshop"]; λs = [1e-3; collect(logrange(1, 1e3, 30)); 1e6]
for s in 1:3
        tally = Dict((k, m) => [0, 0, 0] for k in 1:3, m in 1:2); vary = zeros(2); ratio = [Float64[], Float64[]]; number = 0
        for c in chains
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/lambda-long/$c-once.jls"); J = r.test; A = Float64.(r.profits[s][3]); X = [tune(A, J), o.P[:, J, 2, s], o.P[:, J, 4, s]]
                for k in 1:3, m in 1:2; d = tune(Float64.(r.profits[s][m]), J) .- X[k]; d[abs.(d) .< 1e-4] .= 0; z = (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); tally[(k, m)][maximum(z) <= -2 ? 1 : minimum(z) >= 2 ? 3 : 2] += 1; end
                for a in axes(A, 1); number += 1; for (j, y) in enumerate((1000, 52)); picks = [middle(vec(sum(view(A, a, max(1, d - y):(d - 1), :), dims = 1))) for d in J[1:(end - 13)]]; vary[j] += length(unique(picks)) > 1; push!(ratio[j], λs[clamp(maximum(picks), 2, 31)] / λs[clamp(minimum(picks), 2, 31)]); end; end
        end
        println("cost ", [0.3, 0.5, 0.7][s], " ahead level behind windowing | smoothing: ", join([string(n, " ", tally[(k, 1)], " | ", tally[(k, 2)]) for (k, n) in enumerate(("constant", "frozen, all weeks", "frozen, 52 weeks"))], ", "), @sprintf(" || products whose frozen λ[t] change: all weeks %.0f%%, 52 weeks %.0f%% | median of largest over smallest: %.1f, %.1f", 100 * vary[1] / number, 100 * vary[2] / number, median(ratio[1]), median(ratio[2])))
end
