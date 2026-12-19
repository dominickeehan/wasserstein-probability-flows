# The last x weeks have a third of λ, and past profit fades with a half-life of 52 weeks when λ is tuned. Gaps to the constant λ tuned on all weeks, from saved profits.
using Serialization, Printf, Statistics
text = read("source/pricing/lambda-general-all.jl", String); include_string(Main, text[1:(findfirst("exists(c, group)", text)[1] - 1)]); exists(c, group) = isfile("temp/bidding/out/lambda-state/$c$(group == "new" ? "-general-new" : "-general").jls")
fade(A, J; h = 52) = [A[a, d, middle(vec([0.5^((d - 1 - e) / h) for e in 1:(d - 1)]' * view(A, a, 1:(d - 1), :)))] for a in axes(A, 1), d in J]
for (name, list, group, rules) in (("used to choose", quick, "old", ["last13x0.3", "last26x0.3"]), ("700 other products", quick, "new", ["last13x0.3", "last26x0.3"]), ("8 other supermarkets", slow, "old", ["last13x0.3"])), s in 1:3
        chains = [c for c in list if exists(c, group)]; S = zeros(length(chains), 3 + 2length(rules)); labels = ["constant", "constant smoothing fade", "constant fade"]
        for (i, c) in enumerate(chains)
                J, best, B, names, V = load(c, s, group); best = best[:, J]; equal = B[1][:, J, end]; score(x) = 100 * sum(best .- x) / sum(best .- equal); S[i, 1] = score(tune(B[3], J)); S[i, 2] = score(fade(B[2], J)); S[i, 3] = score(fade(B[3], J)); i == 1 && append!(labels, vcat([[x, x * " fade"] for x in rules]...))
                for (l, x) in enumerate(rules); A = V[findfirst(==(x), names)]; S[i, 2 + 2l] = score(tune(A, J)); S[i, 3 + 2l] = score(fade(A, J)); end
        end
        println(name, " cost ", [0.3, 0.5, 0.7][s], " (", length(chains), @sprintf(") constant %.1f", mean(S[:, 1])), join([(d = S[:, j] .- S[:, 1]; @sprintf(" | %s %+.2f (t %.1f, lower %d higher %d)", labels[j], mean(d), mean(d) / (std(d) / sqrt(length(d))), count(d .< -0.05), count(d .> 0.05))) for j in 3:size(S, 2)]))
end
