# Scores of lambda-long.jl against the constant λ, smoothing and windowing. ARGS are the supermarkets and the tag of the saved files. Positive t means the constant λ earns more.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); tag = length(ARGS) > 1 ? ARGS[2] : ""; chains = [c for c in split(ARGS[1], ",") if isfile("temp/bidding/out/lambda-long/$c$tag.jls")]
for s in 1:3
        S = zeros(length(chains), 0); tally = nothing; names = nothing
        for (i, c) in enumerate(chains)
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/lambda-long/$c$tag.jls"); J = r.test; q = o.products; B = [Float64.(x[q, :, :]) for x in r.profits[s]]; best = r.best[s][q, J]; equal = B[1][:, J, end]; score(x) = 100 * sum(best .- x) / sum(best .- equal); M = [[tune(b, J) for b in B]; [o.P[:, J, l, s] for l in eachindex(o.pairs_xy)]]
                if i == 1; S = zeros(length(chains), length(M)); tally = [[0, 0, 0] for _ in M]; names = ["window", "smooth", "constant"]; append!(names, ["x $(x) y $(y == 1000 ? "all" : y)" for (x, y) in o.pairs_xy]); println("cost ", r.costs[s], "  ", join(names, " | ")); end
                S[i, :] = score.(M); T = [(d = M[3] .- m; d[abs.(d) .< 1e-4] .= 0; all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))) for m in M]; for k in eachindex(M); k == 3 && continue; tally[k][maximum(T[k]) <= -2 ? 1 : minimum(T[k]) >= 2 ? 3 : 2] += 1; end
                println(rpad(c, 12), join([@sprintf("%7.1f", x) for x in S[i, :]]), " | t ", join([@sprintf("%.1f/%.1f", x...) for x in T[4:end]], "  "))
        end
        println("mean        ", join([@sprintf("%7.1f", x) for x in mean(S, dims = 1)])); for k in 4:length(names); d = S[:, k] .- S[:, 3]; @printf("   %s: ahead, level, behind constant %s, lower at %d, higher at %d, mean gap %.2f, t over chains %.1f\n", names[k], tally[k], count(d .< -0.05), count(d .> 0.05), mean(d), mean(d) / (std(d) / sqrt(length(d)))); end; println()
end
