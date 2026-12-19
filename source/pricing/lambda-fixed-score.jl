# Scores of the frozen-λ scheme with x = 13 (main) and x = 8 (check) against windowing, smoothing and constant λ on every finished supermarket. Positive t means the other method earns more.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
chains = [c for c in ["woolworths", "coles", "hofer", "sparSi", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "aeon", "watsons"] if isfile("temp/bidding/out/lambda-fixed/$c.jls")]
for s in 1:3
        S = zeros(0, 5); D = zeros(0, 3); tally = Dict(k => [0, 0, 0] for k in 1:4); better = [0, 0]; worse = [0, 0]; println("cost ", [0.3, 0.5, 0.7][s], "  window smooth constant x13 x8 | t of x13 against constant, x8 against constant, x13 against smoothing, x13 against windowing")
        for c in chains
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/lambda-fixed/$c.jls"); J = r.test; q = o.products; B = [Float64.(x[q, :, :]) for x in r.profits[s]]; best = r.best[s][q, J]; equal = B[1][:, J, end]; score(x) = 100 * sum(best .- x) / sum(best .- equal)
                M = [tune(B[1], J), tune(B[2], J), tune(B[3], J), o.P[:, J, 1, s], o.P[:, J, 2, s]]; t(x, y) = (d = y .- x; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))); T = [t(M[4], M[3]), t(M[5], M[3]), t(M[4], M[2]), t(M[4], M[1])]
                for k in 1:4; tally[k][maximum(T[k]) <= -2 ? 1 : minimum(T[k]) >= 2 ? 3 : 2] += 1; end; for (l, k) in ((1, 4), (2, 5)), a in eachindex(q); g = sum(M[k][a, :]) - sum(M[3][a, :]); better[l] += g > 1e-4; worse[l] += g < -1e-4; end
                half = length(J) ÷ 2; part(x, h) = 100 * sum(best[:, h] .- x[:, h]) / sum(best[:, h] .- equal[:, h]); D = [D; score(M[4]) - score(M[3]) part(M[4], 1:half) - part(M[3], 1:half) part(M[4], (half + 1):length(J)) - part(M[3], (half + 1):length(J))]
                S = [S; score.(M)']; println(rpad(c, 12), join([@sprintf("%7.1f", x) for x in score.(M)]), " | ", join([@sprintf("%.1f/%.1f", x...) for x in T], "  "))
        end
        println("mean        ", join([@sprintf("%7.1f", x) for x in mean(S, dims = 1)]), "\nahead level behind: x13 against constant ", tally[1], ", x8 against constant ", tally[2], ", x13 against smoothing ", tally[3], ", x13 against windowing ", tally[4], " | lower score than constant: x13 ", count(S[:, 4] .< S[:, 3] .- 0.05), ", higher ", count(S[:, 4] .> S[:, 3] .+ 0.05), "; x8 ", count(S[:, 5] .< S[:, 3] .- 0.05), ", higher ", count(S[:, 5] .> S[:, 3] .+ 0.05), " | products better and worse: x13 ", better[1], " ", worse[1], ", x8 ", better[2], " ", worse[2], @sprintf(" | t over chains x13 %.1f x8 %.1f | x13 minus constant, first and second half %.1f %.1f", [(d = S[:, k] .- S[:, 3]; mean(d) / (std(d) / sqrt(length(d)))) for k in 4:5]..., mean(D[:, 2]), mean(D[:, 3])))
        new = [i for i in eachindex(chains) if chains[i] != "woolworths"]; @printf("without Woolworths: constant %.1f x13 %.1f x8 %.1f\n\n", mean(S[new, 3]), mean(S[new, 4]), mean(S[new, 5]))
end
