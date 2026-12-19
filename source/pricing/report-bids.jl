using Serialization, Printf, Statistics

# Report of screen-bids.jl. Regret is the clairvoyant's profit less the method's, and scores are
# 100 × regret ÷ regret of SAA on every earlier price, per product and cost share. Tuned is the
# single best parameter on every earlier decision of the product (SAA on the last N prices is one
# of the choices), scored after the first 25 decisions. Hindsight is the best fixed parameter per
# product.
# julia source/pricing/report-bids.jl FILE...
methods = ["SAA", "windowing", "smoothing", "WPF11", "WPF22"]
warm = 25
for file in ARGS
        r = deserialize(file)
        println("\n", r.category, ", last ", r.N, " prices, ", length(r.results), " products")
        for (s, γ) in enumerate(r.cost_shares)
                tuned, hindsight, profits = Dict(m => Float64[] for m in methods), Dict(m => Float64[] for m in methods), Dict(m => Float64[] for m in [methods; "SAA all"; "clairvoyant"])
                for (name, out) in r.results
                        n = size(out["SAA"], 1)
                        scored = (warm + 1):n
                        best = sum(out["clairvoyant"][scored, 1, s])
                        base = best - sum(out["SAA all"][scored, 1, s])
                        if base <= 1e-9; continue; end
                        push!(profits["SAA all"], sum(out["SAA all"][scored, 1, s])); push!(profits["clairvoyant"], best)
                        for m in methods
                                P = m == "SAA" ? out[m][:, :, s] : hcat(out[m][:, :, s], out["SAA"][:, 1, s])
                                picks = [d == 1 ? size(P, 2) : argmax(vec(sum(P[1:(d - 1), :], dims = 1))) for d in 1:n]
                                earned = sum(P[d, picks[d]] for d in scored)
                                push!(tuned[m], 100 * (best - earned) / base)
                                push!(hindsight[m], 100 * (best - maximum(sum(P[scored, :], dims = 1))) / base)
                                push!(profits[m], earned)
                        end
                end
                @printf("  cost share %.2f (%d products; SAA on every earlier price = 100; profit of SAA all %.0f%% of the clairvoyant's)\n", γ, length(tuned["SAA"]), 100 * sum(profits["SAA all"]) / sum(profits["clairvoyant"]))
                @printf("    %-22s", ""); for m in methods; @printf(" %10s", m); end; println()
                @printf("    %-22s", "tuned, mean"); for m in methods; @printf(" %10.1f", mean(tuned[m])); end; println()
                @printf("    %-22s", "tuned, median"); for m in methods; @printf(" %10.1f", median(tuned[m])); end; println()
                @printf("    %-22s", "hindsight, mean"); for m in methods; @printf(" %10.1f", mean(hindsight[m])); end; println()
                @printf("    %-22s", "profit, % of clairv."); for m in methods; @printf(" %10.1f", 100 * sum(profits[m]) / sum(profits["clairvoyant"])); end; println()
                both(m) = count(i -> tuned[m][i] < min(100, tuned["smoothing"][i], tuned["windowing"][i]) - 1e-9, eachindex(tuned[m]))
                @printf("    WPF11, WPF22 below SAA all, smoothing and windowing in %d, %d of %d products\n", both("WPF11"), both("WPF22"), length(tuned["SAA"]))
                t(a, b) = (d = tuned[a] .- tuned[b]; mean(d) / (std(d) / sqrt(length(d))))
                @printf("    t over products: WPF11 − smoothing %.1f, − windowing %.1f; WPF22 − smoothing %.1f, − windowing %.1f\n", t("WPF11", "smoothing"), t("WPF11", "windowing"), t("WPF22", "smoothing"), t("WPF22", "windowing"))
        end
end
