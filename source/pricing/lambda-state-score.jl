# Scores of lambda-state.jl with λ tuned on all past weeks, against the constant λ. ARGS are the supermarkets and the tag. Negative t means the rule earns more.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); tag = length(ARGS) > 1 ? ARGS[2] : ""; chains = [c for c in split(ARGS[1], ",") if isfile("temp/bidding/out/lambda-state/$c$tag.jls")]
for s in 1:3
        rows = []; names = String[]
        for c in chains
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/lambda-state/$c$tag.jls"); q = o.products; J = r.test; names = o.rules; B = [Float64.(x[q, :, :]) for x in r.profits[s]]; best = r.best[s][q, J]; equal = B[1][:, J, end]; score(x) = 100 * sum(best .- x) / sum(best .- equal); hind(A) = 100 * (sum(best) - sum(maximum(sum(A[a, J, :], dims = 1)) for a in axes(A, 1))) / sum(best .- equal)
                V = [cat(B[3][:, :, 1:1], Float64.(o.P[:, :, :, s, l]), B[3][:, :, end:end]; dims = 3) for l in eachindex(names)]; M = [tune(b, J) for b in vcat(B, V)]; T = [(d = M[3] .- m; d[abs.(d) .< 1e-4] .= 0; all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))) for m in M]
                push!(rows, (; c, S = score.(M), T, H = [hind(B[3]); hind.(V)]))
        end
        S = reduce(hcat, [q.S for q in rows])'; Hd = reduce(hcat, [q.H for q in rows])'; println("cost ", [0.3, 0.5, 0.7][s], @sprintf(" window %.1f smooth %.1f constant %.1f (hindsight %.1f)", mean(S, dims = 1)[1:3]..., mean(Hd[:, 1])))
        for l in eachindex(names); d = S[:, 3 + l] .- S[:, 3]; T = [q.T[3 + l] for q in rows]; @printf("   %-10s %.1f (hindsight %.1f) gap %+.2f t over chains %.1f lower at %d higher at %d, clearly ahead %d behind %d | %s\n", names[l], mean(S[:, 3 + l]), mean(Hd[:, 1 + l]), mean(d), mean(d) / (std(d) / sqrt(length(d))), count(d .< -0.05), count(d .> 0.05), count(t -> maximum(t) <= -2, T), count(t -> minimum(t) >= 2, T), join([@sprintf("%s %+.1f", first(q.c, 5), x) for (q, x) in zip(rows, d)], " ")); end
end
