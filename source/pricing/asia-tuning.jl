using Serialization, Printf, Statistics

# Is the tuning of WPF11 right at the Asian supermarkets? From the runs of every-product-fast.jl with
# grids (100 products per supermarket, every third of draw-300.jl), scores of WPF11, smoothing and
# windowing on the test weeks under the same tuning rules for every method: the most profit since tuning
# started (as in the paper), over the last 13 or 52 weeks only, one parameter per supermarket from the
# total profit of its products so far, and the best parameter in hindsight, for the supermarket and for
# each product. Also where the hindsight best parameters lie on the grids. With low, reads the runs with
# the ten lower WPF11 penalties instead (ParknShop, Econsave and Mydin only).
#       julia source/pricing/asia-tuning.jl [low]
suffix = get(ARGS, 1, "") == "low" ? "-low" : ""
folder = "temp/bidding/out/every-product-fast"
chains = ["coles", "aeon", "watsons", "wellcome", "jasons", "parknshop", "econsave", "mydin"]
methods = [(4, "WPF11"), (2, "smoothing"), (1, "window")]
rules = ["since start", "last 13", "last 52", "pooled", "best fixed", "best each"]

middle(g) = g[div(end + 1, 2)]
best_one(profit) = middle(findall(>=(maximum(profit) - 1e-5), profit))

# Profit on each test week of one product (G is decisions by parameters) when the parameter is tuned on
# the profit of the decisions in window(d) before each test decision d.
tuned_profit(G, test, window) = [G[d, best_one(vec(sum(view(G, window(d), :), dims = 1)))] for d in test]

for (s, cost) in enumerate([0.3, 0.5, 0.7])

        @printf("\ncost %.1f   score of WPF11 / smoothing / windowing under each tuning rule (SAA = 100)\n%-10s", cost, "")
        for r in rules; @printf("%20s", r); end
        println("  | hindsight index WPF11, smoothing (fixed; products at an end)")
        for c in chains

                files = filter(f -> startswith(f, "$c-draw-") && endswith(f, "-noWPF22-grids$suffix.jls"), readdir(folder))
                isempty(files) && continue
                blocks = [deserialize("$folder/$f") for f in files]
                test = blocks[1].test
                C = reduce(vcat, [b.clairvoyant[:, :, s] for b in blocks])
                lost_SAA = sum(C .- reduce(vcat, [b.equal[:, :, s] for b in blocks]))
                score(P) = 100 * sum(C .- P) / lost_SAA
                line, ends = String[], String[]
                for r in rules

                        values = Float64[]
                        for (m, method) in methods

                                G = reduce(vcat, [Float64.(b.grids[m][:, :, :, s]) for b in blocks])
                                N, n = size(G, 1), size(G, 3)
                                P = zeros(N, length(test))
                                if r == "pooled"
                                        total = dropdims(sum(G, dims = 1), dims = 1)
                                        ks = [best_one(vec(sum(view(total, 1:(d - 1), :), dims = 1))) for d in test]
                                        for i in 1:N; P[i, :] = [G[i, d, k] for (d, k) in zip(test, ks)]; end
                                elseif r == "best fixed"
                                        k = best_one(vec(sum(G[:, test, :], dims = (1, 2)))); P .= G[:, test, k]
                                        method != "window" && push!(ends, "$k")
                                elseif r == "best each"
                                        ks = [best_one(vec(sum(G[i, test, :], dims = 1))) for i in 1:N]
                                        for i in 1:N; P[i, :] = G[i, test, ks[i]]; end
                                        method != "window" && push!(ends, @sprintf("%.2f", mean(k -> k <= 2 || k >= n - 1, ks)))
                                else
                                        L = r == "since start" ? 10^6 : parse(Int, split(r)[2])
                                        for i in 1:N; P[i, :] = tuned_profit(G[i, :, :], test, d -> max(1, d - L):(d - 1)); end
                                end
                                push!(values, score(P))

                        end
                        push!(line, @sprintf("%6.1f/%5.1f/%5.1f", values...))

                end
                @printf("%-10s%s  | %s\n", c, join(lpad.(line, 20)), join(ends, " "))

        end
end
