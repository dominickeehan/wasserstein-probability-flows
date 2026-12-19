# A λ[t] that is a third of λ for the last x weeks and λ after that, against the constant λ, smoothing and windowing. Groups are the products used to choose it, 700 other products and eight other supermarkets.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); quick = ["hofer", "sparSi", "galleria", "walmart", "tandt", "loblaws", "nofrills", "metro", "voila", "saveonfoods"]; slow = ["woolworths", "coles", "watsons", "aeon", "spar", "billa", "parknshop", "jasons"]
function load(c, s, group)

        if group == "new"; o = deserialize("temp/bidding/out/lambda-fresh/$c.jls"); J, best, B = o.test, o.best[:, :, s], [Float64.(o.P[m][:, :, :, s]) for m in 1:3]; q = deserialize("temp/bidding/out/lambda-state/$c-general-new.jls")
        else; r = deserialize("temp/bidding/out/price-grids/$c.jls"); J, best, B = r.test, r.best[s], [Float64.(x) for x in r.profits[s]]; q = deserialize("temp/bidding/out/lambda-state/$c-general.jls"); end
        return J, best, B, q.rules, [cat(B[3][:, :, 1:1], Float64.(q.P[:, :, :, s, l]), B[3][:, :, end:end]; dims = 3) for l in eachindex(q.rules)]
end
exists(c, group) = isfile("temp/bidding/out/lambda-state/$c$(group == "new" ? "-general-new" : "-general").jls"); detail = "detail" in ARGS
for (name, list, group, rules) in (("used to choose", quick, "old", ["last4x0.3", "last13x0.3", "last26x0.3"]), ("700 other products", quick, "new", ["last4x0.3", "last13x0.3", "last26x0.3"]), ("8 other supermarkets", slow, "old", ["last13x0.3"])), s in 1:3
        chains = [c for c in list if exists(c, group)]; isempty(chains) && continue; S = zeros(length(chains), 3 + length(rules)); halves = zeros(length(chains), 2, length(rules)); better, worse = zeros(Int, length(rules)), zeros(Int, length(rules)); tally = [[0, 0, 0] for _ in rules, _ in 1:3]
        for (i, c) in enumerate(chains)
                J, best, B, names, V = load(c, s, group); best = best[:, J]; equal = B[1][:, J, end]; M = vcat([tune(b, J) for b in B], [tune(V[findfirst(==(x), names)], J) for x in rules]); score(x, h = 1:length(J)) = 100 * sum(best[:, h] .- x[:, h]) / sum(best[:, h] .- equal[:, h]); S[i, :] = score.(M); half = length(J) ÷ 2
                for l in eachindex(rules); x = M[3 + l]; halves[i, :, l] = [score(x, h) - score(M[3], h) for h in (1:half, (half + 1):length(J))]; g = vec(sum(x .- M[3], dims = 2)); better[l] += count(>(1e-4), g); worse[l] += count(<(-1e-4), g)
                        for (k, m) in enumerate((3, 2, 1)); d = M[m] .- x; d[abs.(d) .< 1e-4] .= 0; z = all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); tally[l, k][maximum(z) <= -2 ? 1 : minimum(z) >= 2 ? 3 : 2] += 1; end; end
        end
        @printf("%s, cost %.1f, %d supermarkets | window %.1f smooth %.1f constant %.1f\n", name, [0.3, 0.5, 0.7][s], length(chains), mean(S[:, 1:3], dims = 1)...)
        for l in eachindex(rules); d = S[:, 3 + l] .- S[:, 3]; @printf("   %-11s %.1f gap %+.2f (t %.1f, halves %+.2f %+.2f) lower at %d higher at %d, products better %d worse %d | ahead level behind constant %s smoothing %s windowing %s%s\n", rules[l], mean(S[:, 3 + l]), mean(d), mean(d) / (std(d) / sqrt(length(d))), mean(halves[:, 1, l]), mean(halves[:, 2, l]), count(d .< -0.05), count(d .> 0.05), better[l], worse[l], tally[l, 1], tally[l, 2], tally[l, 3], detail ? " | " * join([@sprintf("%s %+.1f", first(c, 5), x) for (c, x) in zip(chains, d)], " ") : ""); end
end
