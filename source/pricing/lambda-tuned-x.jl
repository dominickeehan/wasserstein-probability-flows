# Dom's scheme with x tuned per product. Past λ[t] frozen, one λ for the last x weeks tuned on the profit of those weeks, and x from 8, 13, 26, 52 and all weeks (the constant λ) chosen each week by past profit, with the
# middle tied value as in lambda-recorded.jl. Also with ties going to the largest x, as a check. The first line for Woolworths repeats the 20 earlier products.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); twenty = [1, 2, 4, 8, 14, 16, 18, 21, 22, 26, 6, 11, 12, 13, 15, 19, 24, 25, 27, 29]
chains = [c for c in ["woolworths", "coles", "hofer", "sparSi", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "aeon", "watsons"] if isfile("temp/bidding/out/lambda-fixed-long/$c.jls")]; last_tied(A, J) = (past = cumsum(A, dims = 2); [A[a, d, findlast(>=(maximum(past[a, d - 1, :]) - 1e-5), past[a, d - 1, :])] for a in axes(A, 1), d in J])
for s in 1:3
        S = zeros(0, 9); better, worse = 0, 0; tally = zeros(Int, 3, 3); println("cost ", [0.3, 0.5, 0.7][s], "  window smooth constant | x 8, 13, 26, 52 | x tuned, ties to the largest x | t of x tuned against constant")
        for c in chains
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); u = deserialize("temp/bidding/out/lambda-fixed/$c.jls"); v = deserialize("temp/bidding/out/lambda-fixed-long/$c.jls"); J = r.test; H = size(r.best[1], 2); B = [Float64.(x) for x in r.profits[s]]; best = r.best[s][:, J]; equal = B[1][:, J, end]; score(x, q = axes(best, 1)) = 100 * sum(best[q, :] .- x[q, :]) / sum(best[q, :] .- equal[q, :])
                past = cumsum(B[3], dims = 2); constant = [B[3][a, d, d == 1 ? 16 : middle(past[a, d - 1, :])] for a in axes(best, 1), d in 1:H]; F = cat(u.P[:, :, 2, s], u.P[:, :, 1, s], v.P[:, :, 1, s], v.P[:, :, 2, s], constant; dims = 3)
                M = [tune(B[1], J), tune(B[2], J), tune(B[3], J), F[:, J, 1], F[:, J, 2], F[:, J, 3], F[:, J, 4], tune(F, J), last_tied(F, J)]; S = [S; score.(M)']; z = M[8]; g = vec(sum(z .- M[3], dims = 2)); better += count(>(1e-4), g); worse += count(<(-1e-4), g); ts = []
                for (k, m) in enumerate((3, 2, 1)); d = M[m] .- z; d[abs.(d) .< 1e-4] .= 0; t = all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); push!(ts, t); tally[k, maximum(t) <= -2 ? 1 : minimum(t) >= 2 ? 3 : 2] += 1; end
                c == "woolworths" && @printf("20 earlier products constant %.1f x tuned %.1f\n", score(M[3], twenty), score(z, twenty)); println(rpad(c, 12), join([@sprintf("%7.1f", x) for x in S[end, :]]), @sprintf(" | %+.1f  %.1f/%.1f", S[end, 8] - S[end, 3], ts[1]...))
        end
        gap(j, q = axes(S, 1)) = (d = S[q, j] .- S[q, 3]; @sprintf("%+.2f (t %.1f, lower %d higher %d)", mean(d), mean(d) / (std(d) / sqrt(length(d))), count(d .< -0.05), count(d .> 0.05)))
        println("mean        ", join([@sprintf("%7.1f", x) for x in mean(S, dims = 1)]), " | x tuned ", gap(8), ", without Woolworths ", gap(8, [i for i in eachindex(chains) if chains[i] != "woolworths"]), ", ties to the largest x ", gap(9), " | products better ", better, " worse ", worse, " | ahead level behind constant ", tally[1, :], " smoothing ", tally[2, :], " windowing ", tally[3, :], "\n")
end
