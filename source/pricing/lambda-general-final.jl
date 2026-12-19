# The combined general setting. The last 26 weeks have 0.3 λ and older weeks λ, and past profit fades with a half-life of 52 weeks when λ is tuned. Against the constant λ tuned on all weeks and the constant λ with the same fading.
using Serialization, Printf, Statistics
text = read("source/pricing/lambda-general-fade.jl", String); include_string(Main, text[1:(findfirst("for (name, list, group, rules)", text)[1] - 1)])
for (name, list, group) in (("used to choose", quick, "old"), ("700 other products", quick, "new"), ("8 other supermarkets", slow, "old")), s in 1:3
        S = zeros(0, 5); better = zeros(Int, 2); tally = zeros(Int, 3, 3); gaps = String[]
        for c in list
                J, best, B, names, V = load(c, s, group); if c in slow; f = "temp/bidding/out/lambda-state/$c-general26.jls"; isfile(f) || continue; q = deserialize(f); names = q.rules; V = [cat(B[3][:, :, 1:1], Float64.(q.P[:, :, :, s, 1]), B[3][:, :, end:end]; dims = 3)]; end
                best = best[:, J]; equal = B[1][:, J, end]; score(x) = 100 * sum(best .- x) / sum(best .- equal); z = fade(V[findfirst(==("last26x0.3"), names)], J); a = tune(B[3], J); M = [tune(B[1], J), tune(B[2], J), a, fade(B[3], J), z]; S = [S; score.(M)']; g = vec(sum(z .- a, dims = 2)); better .+= [count(>(1e-4), g), count(<(-1e-4), g)]; push!(gaps, @sprintf("%s %+.1f", first(c, 5), S[end, 5] - S[end, 3]))
                for (k, m) in enumerate((3, 2, 1)); d = M[m] .- z; d[abs.(d) .< 1e-4] .= 0; t = all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); tally[k, maximum(t) <= -2 ? 1 : minimum(t) >= 2 ? 3 : 2] += 1; end
        end
        isempty(S) && continue; d = S[:, 5] .- S[:, 3]; @printf("%s cost %.1f (%d) window %.1f smooth %.1f constant %.1f constant fading %.1f combined %.1f | gap %+.2f (t %.1f) lower %d higher %d, products better %d worse %d | ahead level behind constant %s smoothing %s windowing %s | %s\n", name, [0.3, 0.5, 0.7][s], size(S, 1), mean(S, dims = 1)..., mean(d), mean(d) / (std(d) / sqrt(length(d))), count(d .< -0.05), count(d .> 0.05), better..., tally[1, :], tally[2, :], tally[3, :], join(gaps, " "))
end
