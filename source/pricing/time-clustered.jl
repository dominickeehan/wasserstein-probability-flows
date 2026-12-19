using Serialization, Printf, Statistics
include("report-functions.jl")

# t statistics that allow for common shocks across products. Differences in profit lost between
# two methods (one shared tuned parameter per method, as in pooled-general.jl) are summed over
# the products deciding in each block of four calendar weeks, and the t statistic of the mean
# block difference uses a Newey-West standard error with four lags (prices are held 13 weeks, so
# neighbouring blocks overlap). COST selects the seller cost. julia time-clustered.jl FILE...
H = 13; rule = 1
warm = parse(Int, get(ENV, "WARM", "25"))
runs = [deserialize(f) for f in ARGS]
r1 = runs[1]
h = findfirst(==(H), r1.horizons)
products = [(v, r.N) for r in runs for v in values(r.results)]
longest = maximum(length(v.series) for (v, N) in products)
names = ["SAA", "windowing", "smoothing", "WPF11", "WPF22", "SAA rescaled", "smoothing rescaled", "WPF11 rescaled", "regular"]
tests = [("WPF11", "SAA"), ("WPF11", "windowing"), ("WPF11", "smoothing"), ("WPF22", "smoothing"), ("WPF11", "SAA rescaled"), ("WPF11 rescaled", "SAA rescaled"), ("WPF11 rescaled", "smoothing rescaled"), ("WPF11 rescaled", "regular")]
function newey_west(d, lags)
        n = length(d); e = d .- mean(d)
        variance = sum(e .^ 2) / n
        for l in 1:lags; variance += 2 * (1 - l / (lags + 1)) * sum(e[(l + 1):n] .* e[1:(n - l)]) / n; end
        return mean(d) / sqrt(variance / n)
end
println(join([r.label for r in runs], " + "), ": t statistics over blocks of four weeks (Newey-West, four lags)")
@printf("  %-5s", "cost"); for (a, b) in tests; @printf(" %s", replace(a * "/" * b, " rescaled" => "-r", "smoothing" => "smooth", "windowing" => "window", "regular" => "rule")); end; println("   blocks")
for γ in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9]
        s = findfirst(==(("seller", γ)), r1.cases)
        picks = Dict{String, Dict{Int, Int}}()
        for m in names
                if m in ("SAA", "SAA rescaled", "regular"); continue; end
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
                        picks[m][c] = next == 1 ? K : last_best(round.(totals, digits = 9))
                end
        end
        earned = Dict(m => Dict{Int, Float64}() for m in names)
        for (v, N) in products
                offset = longest - length(v.series); scale = median(v.series[1:N])
                for (d, t) in enumerate(v.decisions)
                        if d <= warm; continue; end
                        block = (offset + t) ÷ 4
                        for m in names
                                x = if m in ("SAA", "SAA rescaled", "regular")
                                        v.out[m][d, 1, s, rule, h]
                                else
                                        nest = endswith(m, "rescaled") ? "SAA rescaled" : "SAA"
                                        k = picks[m][offset + t]
                                        k > size(v.out[m], 2) ? v.out[nest][d, 1, s, rule, h] : v.out[m][d, k, s, rule, h]
                                end
                                earned[m][block] = get(earned[m], block, 0.0) + x / scale
                        end
                end
        end
        blocks = sort(collect(keys(earned["SAA"])))
        @printf("  %-5.1f", γ)
        for (a, b) in tests; @printf(" %8.1f", newey_west([earned[b][c] - earned[a][c] for c in blocks], 4)); end
        @printf("   %d\n", length(blocks))
end
