using Serialization, Printf, Statistics
include("report-functions.jl")

# As pooled-rival-price.jl (one parameter per method for all products, chosen at each decision
# by total past profit over every product), for the output of screen-rival-price.jl or
# screen-two-rivals.jl with whatever methods the files hold. Prints the mean score of every
# method (SAA all = 100) and t statistics of WPF11 and WPF22 against the others (difference in
# profit lost as a share of the clairvoyant's profit, across products).
# HORIZON, RULE and SIDE select the horizon, reference rule and side. DUMP names a file for the
# per-product profit lost by every method. VERSUS names a method and prints the t statistic of
# every other method against it instead. julia pooled-general.jl FILE...
H = parse(Int, get(ENV, "HORIZON", "13")); rule = parse(Int, get(ENV, "RULE", "1")); side = get(ENV, "SIDE", "seller")
# TUNE is the number of past weeks whose finished decisions are used to choose the parameter.
tune = parse(Int, get(ENV, "TUNE", "100000"))
# WARM is the number of first decisions left unscored (25 unless set).
warm = parse(Int, get(ENV, "WARM", "25"))
runs = [deserialize(f) for f in ARGS]
r1 = runs[1]
h = findfirst(==(H), r1.horizons)
# LEVELS=LOW:HIGH keeps the products with that many distinct prices in the 117 weeks before the
# first decision.
levels = parse.(Int, split(get(ENV, "LEVELS", "0:100000"), ":"))
kept(v) = levels[1] <= length(unique(v.series[1:min(117, end)])) <= levels[2]
products = [(v, r.N) for r in runs for v in values(r.results) if kept(v)]
names = [n for r in runs for (n, v) in r.results if kept(v)]
dump = Dict{Float64, Any}()
longest = maximum(length(v.series) for (v, N) in products)
present = keys(first(values(r1.results)).out)
bases = [m for m in ["SAA", "windowing", "smoothing", "WPF11", "WPF22", "WPF11 min", "WPF22 min"] if m in present]
tuned = bases
name(m) = replace(m, "windowing" => "window", "smoothing" => "smooth", " min" => "m", "SAA all" => "SAAall")
columns = ["last"; "regular"; tuned]
println(join([r.label for r in runs], " + "), ": ", length(products), " products, price held ", H, " weeks, ", rule == 1 ? "fixed" : "tracking", " reference, one parameter per method for all products")
@printf("  %-13s", ""); for m in columns; @printf(" %8s", name(m)); end; println()
against = [m for m in ["SAA", "windowing", "smoothing"] if m in tuned]
for s in eachindex(r1.cases)
        if r1.cases[s][1] != side; continue; end
        rows = [Dict{String, Float64}() for _ in products]
        scored(v) = (warm + 1):length(v.decisions)
        for (i, (v, N)) in enumerate(products)
                best = sum(v.out["clairvoyant"][scored(v), 1, s, rule, h])
                rows[i]["clairvoyant"] = best
                for m in ["SAA all", "last", "regular", "SAA"]; rows[i][m] = best - sum(v.out[m][scored(v), 1, s, rule, h]); end
        end
        for m in tuned
                if startswith(m, "SAA"); continue; end
                nest = "SAA"
                K = size(first(values(r1.results)).out[m], 2) + 1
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
                oldest = 1
                for c in 1:(longest + 1)
                        while next <= length(weeks) && weeks[next] < c; totals .+= known[weeks[next]]; next += 1; end
                        while oldest < next && weeks[oldest] < c - tune; totals .-= known[weeks[oldest]]; oldest += 1; end
                        pick_at[c] = oldest == next ? K : last_best(round.(totals, digits = 9))
                end
                for (i, (v, N)) in enumerate(products)
                        P, offset = tables[i]
                        scale = median(v.series[1:N])
                        rows[i][m] = rows[i]["clairvoyant"] - scale * sum(P[d, pick_at[offset + v.decisions[d]]] for d in scored(v))
                end
        end
        for (i, (v, N)) in enumerate(products); rows[i]["scale"] = median(v.series[1:N]); end
        dump[r1.cases[s][2]] = [(names[i], products[i][1].series, rows[i]) for i in eachindex(rows)]
        rows = [r for r in rows if r["SAA all"] > 1e-9 && r["clairvoyant"] > 1e-9]
        @printf("  %-6s %5.2f ", r1.cases[s][1], r1.cases[s][2])
        for m in columns; @printf(" %8.1f", mean(100 * r[m] / r["SAA all"] for r in rows)); end
        t(a, b) = (d = [(r[a] - r[b]) / r["clairvoyant"] for r in rows]; mean(d) / (std(d) / sqrt(length(d))))
        below(a, b) = count(r[a] < r[b] - 1e-12 for r in rows)
        if haskey(ENV, "VERSUS")
                println(); @printf("    t against %-8s", name(ENV["VERSUS"]))
                for m in columns; m == ENV["VERSUS"] ? @printf(" %8s", "") : @printf(" %8.1f", t(m, ENV["VERSUS"])); end; println()
                continue
        end
        print("   t")
        for w in [m for m in ["WPF11", "WPF22", "WPF22 min"] if m in tuned]
                @printf(" %s:", name(w)); for b in against; @printf(" %s %.1f", name(b), t(w, b)); end
        end
        @printf("   WPF22 below smooth in %d, above in %d of %d\n", below("WPF22", "smoothing"), below("smoothing", "WPF22"), length(rows))
end
if haskey(ENV, "DUMP"); serialize(ENV["DUMP"], dump); end
