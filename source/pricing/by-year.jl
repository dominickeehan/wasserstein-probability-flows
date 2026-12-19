using Serialization, Printf, Statistics
include("report-functions.jl")

# Profit lost by calendar year of the decision (share of the clairvoyant's profit in that year,
# summed over products), with one shared tuned parameter per method as in pooled-rival-price.jl.
# Series end on 12 December 2026. COST selects the seller cost share.
# julia by-year.jl FILE...
H = 13; rule = 1; γ = parse(Float64, get(ENV, "COST", "0.5"))
# WARM is the number of first decisions left unscored (25 unless set).
warm = parse(Int, get(ENV, "WARM", "25"))
runs = [deserialize(f) for f in ARGS]
r1 = runs[1]
h = findfirst(==(H), r1.horizons); s = findfirst(==(("seller", γ)), r1.cases)
products = [(v, r.N) for r in runs for v in values(r.results)]
longest = maximum(length(v.series) for (v, N) in products)
# Year of week c of the longest series. Series end on the last Saturday of the file named by
# SATURDAYS (one date per line, weeks without price records left out), or on 12 December 2026
# with every week present if none is given.
saturdays = haskey(ENV, "SATURDAYS") ? readlines(ENV["SATURDAYS"]) : String[]
year_of(c) = isempty(saturdays) ? 2026 - (longest - c + 2) ÷ 52 : parse(Int, saturdays[end - (longest - c)][1:4])
present = keys(first(values(r1.results)).out)
names = [m for m in ["SAA", "windowing", "smoothing", "WPF11", "WPF22", "SAA rescaled", "smoothing rescaled", "WPF11 rescaled", "WPF22 rescaled", "regular"] if m in present]
lost = Dict(m => Dict{Int, Float64}() for m in names); best = Dict{Int, Float64}()
picks = Dict{String, Dict{Int, Int}}(); chosen = Dict(m => Dict{Int, Vector{Int}}() for m in names)
for m in names
        if m in ("SAA", "SAA rescaled", "regular", "last"); continue; end
        nest = endswith(m, "rescaled") ? "SAA rescaled" : "SAA"
        K = size(first(values(r1.results)).out[m], 2) + 1
        known = Dict{Int, Vector{Float64}}()
        for (v, N) in products
                P = hcat(v.out[m][:, :, s, rule, h], v.out[nest][:, 1, s, rule, h]) ./ median(v.series[1:N])
                offset = longest - length(v.series)
                for (d, t) in enumerate(v.decisions); known[offset + t + H - 1] = get(known, offset + t + H - 1, zeros(K)) .+ P[d, :]; end
        end
        weeks = sort(collect(keys(known))); totals = zeros(K); next = 1; picks[m] = Dict{Int, Int}()
        for c in 1:(longest + 1)
                while next <= length(weeks) && weeks[next] < c; totals .+= known[weeks[next]]; next += 1; end
                picks[m][c] = all(==(0), totals) ? K : last_best(totals)
        end
end
for (v, N) in products
        offset = longest - length(v.series); scale = median(v.series[1:N])
        for (d, t) in enumerate(v.decisions)
                if d <= warm; continue; end
                y = year_of(offset + t)
                top = v.out["clairvoyant"][d, 1, s, rule, h] / scale
                best[y] = get(best, y, 0.0) + top
                for m in names
                        earned = if m in ("SAA", "SAA rescaled", "regular", "last")
                                v.out[m][d, 1, s, rule, h]
                        else
                                nest = endswith(m, "rescaled") ? "SAA rescaled" : "SAA"
                                k = picks[m][offset + t]
                                push!(get!(chosen[m], y, Int[]), k)
                                k > size(v.out[m], 2) ? v.out[nest][d, 1, s, rule, h] : v.out[m][d, k, s, rule, h]
                        end
                        lost[m][y] = get(lost[m], y, 0.0) + top - earned / scale
                end
        end
end
println(join([r.label for r in runs], " + "), ", seller cost ", γ, ", price held 13 weeks: profit lost, % of the clairvoyant's, by year of decision (most chosen parameter index in brackets, last index = SAA)")
@printf("  %-6s", "year"); for m in names; @printf(" %18s", replace(m, " rescaled" => "-r")); end; println()
for y in sort(collect(keys(best)))
        @printf("  %-6d", y)
        for m in names
                mode = haskey(chosen[m], y) ? (c = chosen[m][y]; argmax(k -> count(==(k), c), unique(c))) : 0
                @printf(" %13.1f [%2d]", 100 * lost[m][y] / best[y], mode)
        end
        println()
end
