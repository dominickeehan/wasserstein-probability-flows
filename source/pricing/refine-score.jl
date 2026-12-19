# Total scores of the new methods beside windowing, smoothing and WPF11 on the same products and test weeks. Equal weights = 100.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)])
mid(g) = g[div(end + 1, 2)]; middle2(V) = (G = findall(>=(maximum(V) - 1e-5), V); e = mid(sort(unique(g[2] for g in G))); (mid(sort([g[1] for g in G if g[2] == e])), e))
chains = [c for c in ("woolworths", "coles", "hofer", "sparSi", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "aeon", "watsons") if isfile("temp/bidding/out/refine/$c.jls")]
names = ["previous", "window", "smooth", "WPF11", "DLBA W2", "common", "similar"]
for s in 1:3
        tally = zeros(Int, length(names), 3); S = zeros(0, length(names)); zero = Float64[]; dt = zeros(0, 4); println("cost ", [0.3, 0.5, 0.7][s], "\n", rpad("", 12), join(lpad.(names, 13)))
        for c in chains
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/refine/$c.jls"); haskey(o, "tuned") || continue; J = r.test; best = r.best[s][:, J]; B = r.profits[s]; equal = Float64.(B[1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); ends(P) = cat(B[3][:, :, 1:1], P[:, :, :, s], B[3][:, :, end:end]; dims = 3)
                D = Float64.(o["DLBA"][:, :, :, :, s]); C = cumsum(D, dims = 2); g = [middle2(C[a, d - 1, :, :]) for a in axes(D, 1), d in J]; push!(zero, mean(x[2] == 1 for x in g)); dlba = [D[a, d, g[a, k]...] for a in axes(D, 1), (k, d) in enumerate(J)]
                M = [Float64.(B[2][:, J, 1]), tune(B[1], J), tune(B[2], J), tune(B[3], J), dlba, tune(o["common"][:, :, :, s], J), tune(o["similar"][:, :, :, s], J)]
                t(x, y) = (d = y .- x; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))); for k in eachindex(M); v = t(M[4], M[k]); tally[k, maximum(v) <= -2 ? 1 : minimum(v) >= 2 ? 3 : 2] += 1; end; S = [S; score.(M)']
                println(rpad(c, 12), join([@sprintf("%13.1f", score(x)) for x in M]), "   t WPF11 against ", join([@sprintf("%s %.1f %.1f", names[k], t(M[4], M[k])...) for k in (1, 5, 6, 7)], ", "))
        end
        println(rpad("mean", 12), join([@sprintf("%13.2f", x) for x in mean(S, dims = 1)])); println("WPF11 ahead / level / behind: ", join(["$(names[k]) $(tally[k, :])" for k in eachindex(names) if k != 4], ", "), " | t over chains of WPF11 minus each ", join([@sprintf("%s %.1f", names[k], t_products(S[:, 4] .- S[:, k])) for k in eachindex(names) if k != 4], ", "), " | DLBA radius 0 ", round(100 * mean(zero)), "%")
end
println("\nWPF22 on the first 10 products of each supermarket")
for s in 1:3; S = zeros(0, 4); tally = zeros(Int, 3); for c in chains
        r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/refine/$c.jls"); (haskey(o, "WPF22") && size(o["WPF22"], 1) == 10) || continue; J = r.test; q = 1:10; best = r.best[s][q, J]; B = [x[q, :, :] for x in r.profits[s]]; equal = Float64.(B[1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal)
        P = cat(B[3][:, :, 1:1], o["WPF22"][:, :, :, s], B[3][:, :, end:end]; dims = 3); M = [tune(B[1], J), tune(B[2], J), tune(B[3], J), tune(P, J)]; d = M[3] .- M[4]; v = (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); tally[maximum(v) <= -2 ? 1 : minimum(v) >= 2 ? 3 : 2] += 1; S = [S; score.(M)']; @printf("%.1f %-12s window %.1f smooth %.1f WPF11 %.1f WPF22 %.1f | t WPF22 against WPF11 %.1f %.1f\n", r.costs[s], c, score.(M)..., v...); end
        isempty(S) || println("mean ", round.(mean(S, dims = 1), digits = 2), " WPF22 ahead / level / behind WPF11 ", tally, ", t over chains ", round(t_products(S[:, 4] .- S[:, 3]), digits = 1)); end

println("\nVarying λ[t], on 10 products at Coles, Aeon and Watsons and 30 elsewhere")
for s in 1:3; S = zeros(0, 7); hind = zeros(0, 5); tally = zeros(Int, 4, 3); println("cost ", [0.3, 0.5, 0.7][s], "   window smooth WPF11 | all fitted, old frozen, new price, tuned frozen | t of each against WPF11 | hindsight of WPF11 and the first three"); for c in chains
        r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/refine/$c.jls"); haskey(o, "tuned") || continue; J = r.test; q = axes(o["A"], 1); best = r.best[s][q, J]; B = [x[q, :, :] for x in r.profits[s]]; equal = Float64.(B[1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal)
        ends(P) = cat(B[3][:, :, 1:1], P[:, :, :, s], B[3][:, :, end:end]; dims = 3); V = [B[3], ends(o["A"]), ends(o["B"]), ends(o["D"])]; M = [tune(B[1], J), tune(B[2], J), tune.(V, Ref(J))..., Float64.(o["tuned"][:, J, s])]; h = [100 * (sum(best) - sum(maximum(sum(Float64.(P[a, J, :]), dims = 1)) for a in q)) / sum(best .- equal) for P in V]
        ts = [(d = M[3] .- M[k]; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))) for k in 4:7]; for k in 1:4; tally[k, maximum(ts[k]) <= -2 ? 1 : minimum(ts[k]) >= 2 ? 3 : 2] += 1; end; S = [S; score.(M)']; hind = [hind; [h; 0.0]']
        println(rpad(c, 12), length(q), " ", join([@sprintf("%6.1f", x) for x in score.(M)]), " | ", join([@sprintf("%.1f/%.1f", x...) for x in ts], "  "), " | ", join([@sprintf("%.1f", x) for x in h], " ")); end
        isempty(S) || println("mean ", round.(mean(S, dims = 1), digits = 2), " ahead / level / behind WPF11 ", [tally[k, :] for k in 1:4], " t over chains against WPF11 ", [round(t_products(S[:, k] .- S[:, 3]), digits = 1) for k in 4:7], " hindsight ", round.(mean(hind, dims = 1)[1:4], digits = 2)); end

println("\nPrevious price, similar weeks and WPF11, with Hong Kong"); for s in 1:3; S = zeros(0, 4); for c in chains
        r = deserialize("temp/bidding/out/price-grids/$c.jls"); o = deserialize("temp/bidding/out/refine/$c.jls"); J = r.test; best = r.best[s][:, J]; B = r.profits[s]; equal = Float64.(B[1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); M = [Float64.(B[2][:, J, 1]), tune(B[2], J), tune(o["similar"][:, :, :, s], J), tune(B[3], J)]; d = M[3] .- M[4]; S = [S; score.(M)']
        c in ("aeon", "watsons") && @printf("%.1f %s previous %.1f smooth %.1f similar %.1f WPF11 %.1f | t WPF11 against similar %.1f %.1f\n", r.costs[s], c, score.(M)..., newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); end; println("mean of all ", round.(mean(S, dims = 1), digits = 2)); end
