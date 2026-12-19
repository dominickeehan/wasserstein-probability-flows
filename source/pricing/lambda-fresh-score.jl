# Scores of lambda-fresh.jl. λ[t] is a third of λ at price rises. Positive t means the rule earns less than the other method.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); chains = [c for c in ["hofer", "sparSi", "galleria", "walmart", "tandt", "loblaws", "nofrills", "metro", "voila", "saveonfoods"] if isfile("temp/bidding/out/lambda-fresh/$c.jls")]
for s in 1:3
        S = zeros(0, 4); tally = [[0, 0, 0] for _ in 1:5]; better, worse = 0, 0; println("cost ", [0.3, 0.5, 0.7][s], "  window smooth constant rule | t of the rule against constant, smoothing")
        for c in chains
                o = deserialize("temp/bidding/out/lambda-fresh/$c.jls"); J = o.test; best = o.best[:, J, s]; equal = Float64.(o.P[1][:, J, end, s]); score(x) = 100 * sum(best .- x) / sum(best .- equal); M = [tune(o.P[m][:, :, :, s], J) for m in 1:4]; S = [S; score.(M)']
                t(x, y) = (d = y .- x; d[abs.(d) .< 1e-4] .= 0; all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))); T = [t(M[4], M[3]), t(M[4], M[2]), t(M[4], M[1]), t(M[3], M[2]), t(M[3], M[1])]
                for k in 1:5; tally[k][maximum(T[k]) <= -2 ? 1 : minimum(T[k]) >= 2 ? 3 : 2] += 1; end; g = vec(sum(M[4] .- M[3], dims = 2)); better += count(>(1e-4), g); worse += count(<(-1e-4), g)
                println(rpad(c, 12), join([@sprintf("%7.1f", x) for x in S[end, :]]), @sprintf(" | %+.1f | %.1f/%.1f  %.1f/%.1f", S[end, 4] - S[end, 3], T[1]..., T[2]...))
        end
        d = S[:, 4] .- S[:, 3]; println("mean        ", join([@sprintf("%7.1f", x) for x in mean(S, dims = 1)]), @sprintf(" | gap %+.2f, t over chains %.1f, lower at %d, higher at %d, products better %d worse %d", mean(d), mean(d) / (std(d) / sqrt(length(d))), count(d .< -0.05), count(d .> 0.05), better, worse))
        println("   ahead level behind: rule against constant ", tally[1], ", rule against smoothing ", tally[2], ", windowing ", tally[3], "; constant against smoothing ", tally[4], ", windowing ", tally[5], "\n")
end
