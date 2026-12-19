using Serialization, Printf, Statistics
include("report-functions.jl")

# As report-rival-price.jl, but with one parameter per method for all products of the given
# files: at each decision the parameter with the highest total past profit over every product
# (profits divided by the product's median first-N price, only decisions whose weeks are over,
# SAA on the last N prices among the choices). Needs series that end in the same week.
# HORIZON and RULE select the horizon and reference rule. julia pooled-rival-price.jl FILE...
H = parse(Int, get(ENV, "HORIZON", "13")); rule = parse(Int, get(ENV, "RULE", "1"))
runs = [deserialize(f) for f in ARGS]
r1 = runs[1]
h = findfirst(==(H), r1.horizons)
products = [(v, r.N) for r in runs for v in values(r.results)]
longest = maximum(length(v.series) for (v, N) in products)
println(join([r.label for r in runs], " + "), ": ", length(products), " products, price held ", H, " weeks, ", rule == 1 ? "fixed" : "tracking", " reference, one parameter per method for all products")
@printf("  %-14s", ""); for m in ["last", "regular", "SAAall-r", "SAA", "window", "smooth", "WPF11", "WPF22", "SAA-r", "window-r", "smooth-r", "WPF11-r", "WPF22-r"]; @printf(" %8s", m); end; println()
for s in eachindex(r1.cases)
        rows = [Dict{String, Float64}() for _ in products]
        scored(v) = (warm + 1):length(v.decisions)
        for (i, (v, N)) in enumerate(products)
                best = sum(v.out["clairvoyant"][scored(v), 1, s, rule, h])
                rows[i]["clairvoyant"] = best
                for m in ["SAA all", "SAA all rescaled", "last", "regular", "SAA", "SAA rescaled"]; rows[i][m] = best - sum(v.out[m][scored(v), 1, s, rule, h]); end
        end
        for m in methods
                if startswith(m, "SAA"); continue; end
                nest = endswith(m, "rescaled") ? "SAA rescaled" : "SAA"
                K = size(r1.results[first(keys(r1.results))].out[m], 2) + 1
                # Events (calendar week the profit is known, parameter profits) of every product.
                known = Dict{Int, Vector{Float64}}()
                tables = []
                for (v, N) in products
                        P = hcat(v.out[m][:, :, s, rule, h], v.out[nest][:, 1, s, rule, h]) ./ median(v.series[1:N])
                        offset = longest - length(v.series)
                        for (d, t) in enumerate(v.decisions); known[offset + t + H - 1] = get(known, offset + t + H - 1, zeros(K)) .+ P[d, :]; end
                        push!(tables, (P, offset))
                end
                weeks = sort(collect(keys(known)))
                totals = zeros(K); pick_at = Dict{Int, Int}(); next = 1
                for c in 1:(longest + 1)
                        while next <= length(weeks) && weeks[next] < c; totals .+= known[weeks[next]]; next += 1; end
                        pick_at[c] = all(==(0), totals) ? K : last_best(totals)
                end
                for (i, (v, N)) in enumerate(products)
                        P, offset = tables[i]
                        scale = median(v.series[1:N])
                        rows[i][m] = rows[i]["clairvoyant"] - scale * sum(P[d, pick_at[offset + v.decisions[d]]] for d in scored(v))
                end
        end
        rows = [r for r in rows if r["SAA all"] > 1e-9 && r["clairvoyant"] > 1e-9]
        @printf("  %-6s %5.2f ", r1.cases[s][1], r1.cases[s][2])
        for m in ["last"; "regular"; "SAA all rescaled"; methods]; @printf(" %8.1f", mean(100 * r[m] / r["SAA all"] for r in rows)); end
        t(a, b) = (d = [(r[a] - r[b]) / r["clairvoyant"] for r in rows]; mean(d) / (std(d) / sqrt(length(d))))
        @printf("   t WPF22 v smooth %.1f, v smooth-r %.1f, v SAA-r %.1f; WPF22-r v smooth-r %.1f\n", t("WPF22", "smoothing"), t("WPF22", "smoothing rescaled"), t("WPF22", "SAA rescaled"), t("WPF22 rescaled", "smoothing rescaled"))
end
