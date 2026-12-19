# The rule that divides λ[t] by 3 at price rises against the constant λ, for the three groups of products. Gap in score, gap in each half of the test weeks, products better and worse, and clear differences from smoothing and windowing.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); quick = ["hofer", "sparSi", "galleria", "walmart", "tandt", "loblaws", "nofrills", "metro", "voila", "saveonfoods"]; slow = ["woolworths", "coles", "watsons", "aeon", "spar", "parknshop", "billa", "jasons"]
function saved(c, tag, s); r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/lambda-state/$c$tag.jls"); l = findfirst(==("up3"), o.rules); B = [Float64.(x) for x in r.profits[s]]; return r.test, r.best[s], [B; [cat(B[3][:, :, 1:1], Float64.(o.P[:, :, :, s, l]), B[3][:, :, end:end]; dims = 3)]], r.typical; end
function fresh(c, s); o = deserialize("temp/bidding/out/lambda-fresh/$c.jls"); return o.test, o.best[:, :, s], [Float64.(o.P[m][:, :, :, s]) for m in 1:4], o.typical; end
groups = [("used to choose the rule", [(c, s -> saved(c, "", s)) for c in quick]), ("8 other supermarkets", [(c, s -> saved(c, "-other", s)) for c in slow]), ("700 new products", [(c, s -> fresh(c, s)) for c in quick])]
for s in 1:3, (name, list) in [groups; [("both tests together", [groups[2][2]; groups[3][2]])]]
        G = zeros(0, 7); better, worse = 0, 0; tally = Dict((k, m) => [0, 0, 0] for k in 3:4, m in 1:3)
        for (c, f) in list
                J, best, A, typical = f(s); best = best[:, J]; equal = A[1][:, J, end]; M = [tune(a, J) for a in A]; score(x, h = 1:length(J)) = 100 * sum(best[:, h] .- x[:, h]) / sum(best[:, h] .- equal[:, h]); half = length(J) ÷ 2; h1, h2 = 1:half, (half + 1):length(J)
                G = [G; score(M[1]) score(M[2]) score(M[3]) score(M[4]) score(M[4]) - score(M[3]) score(M[4], h1) - score(M[3], h1) score(M[4], h2) - score(M[3], h2)]; g = vec(sum(M[4] .- M[3], dims = 2)); better += count(>(1e-4), g); worse += count(<(-1e-4), g)
                for k in 3:4, m in 1:3; m == k && continue; d = M[m] .- M[k]; d[abs.(d) .< 1e-4] .= 0; z = all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); tally[(k, m)][maximum(z) <= -2 ? 1 : minimum(z) >= 2 ? 3 : 2] += 1; end
        end
        d = G[:, 5]; m = mean(G, dims = 1); @printf("cost %.1f %-24s window %.1f smooth %.1f constant %.1f rule %.1f | gap %+.2f (t %.1f, halves %+.2f %+.2f) lower at %d higher at %d of %d | products better %d worse %d | rule against constant %s, smoothing %s, windowing %s | constant against smoothing %s, windowing %s\n", [0.3, 0.5, 0.7][s], name, m[1:5]..., mean(d) / (std(d) / sqrt(length(d))), m[6], m[7], count(d .< -0.05), count(d .> 0.05), length(d), better, worse, tally[(4, 3)], tally[(4, 2)], tally[(4, 1)], tally[(3, 2)], tally[(3, 1)])
end
