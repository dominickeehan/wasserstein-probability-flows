using CSV, LinearAlgebra, Statistics, Printf, Serialization, Distributed
BLAS.set_num_threads(1)

include("../sparse-interior-point-WPF-weights.jl")
include("gp-on-time.jl")

# Forecasts the GDT prices of the five products with weighted VARs whose order (0, 1 or 2) and form
# (log prices or prices) are tuned over time together with the weighting parameter. A VAR of order 0
# is the weighted mean. Every method picks its order, form and parameter at each auction as the
# candidate of lowest total squared error over its past forecasts that have ended (middle of ties),
# so SAA picks among equally weighted VARs. Forecasts are scored by the squared L2 error in $/t at
# that horizon and reported as root mean squared error with SAA = 100. The first quarter of the
# data is only collected, the next quarter tunes and the last half is the test. DATA runs the same
# setup on another data set of FOLDER/data-sets.tsv.
# [DATA=gdt-dairy FOLDER=data/forecasting/ten-data-sets HORIZONS="12 24 48" ORDERS="0 1 2" RANGES=set FORM= PART=all DLBA=no GUARD=no GP=yes OUT=] julia -t 16 source/dairy/gdt-var-tuned-order.jl
data, folder = get(ENV, "DATA", "gdt-dairy"), get(ENV, "FOLDER", "data/forecasting/ten-data-sets")
entry = only([row for row in CSV.File("$folder/data-sets.tsv"; delim = '\t') if row.name == data])
rows = collect(CSV.File("$folder/$data.csv"))
series = collect(propertynames(rows[1])[2:end])

# Values as published, apart from GDT prices which are in $1,000/t. Data
# sets marked raw (rates, spreads and series that reach zero) are never logged. FORM raw or logs
# keeps only that form for a data set that has both.
unit = data == "gdt-dairy" ? 1000 : 1
prices = [Float64[getproperty(row, s) for s in series]/unit for row in rows]
kept_form = get(ENV, "FORM", String(entry.form))
forms = kept_form == "raw" ? ["prices"] : kept_form == "logs" ? ["logs"] : ["logs", "prices"]
X = Dict(form => form == "logs" ? [log.(x) for x in prices] : prices for form in forms)
dates = [String(string(row.Date)) for row in rows]
per_year = Dict("weekly" => 52, "fortnightly" => 24, "monthly" => 12, "two-monthly" => 6, "quarterly" => 4, "half-yearly" => 2, "yearly" => 1)[entry.frequency]
T, J = length(prices), length(series)
tune_start, test_start = ceil(Int, T/4) + 1, T ÷ 2 + 1

# Horizons in periods ahead (two auctions a month for GDT) and the VAR orders to tune over. RANGES
# rule sets every list of λ by the rule below, which data sets other than GDT always use. DLBA yes
# adds DLBA W2 (Wp_DRO_weights with the W2-DRO regression of dlba-w2.jl) on orders 0 and 1 only.
# With GUARD yes the forecast that is issued and scored cannot move a
# series further from its latest value than the largest move that series has shown over the same
# number of periods so far, while tuning stays on the errors before the guard. PART low, high or
# middle keeps the 15 lowest, the 15 highest or the 8th to 23rd of the 30 values of λ of each WPF,
# always with λ = ∞ (equal weights). GP no leaves out the Gaussian process, which takes most of the time
# on long histories. OUT is a name added to the saved .jls file.
lengths = parse.(Int, split(get(ENV, "HORIZONS", "12 24 48")))
orders = parse.(Int, split(get(ENV, "ORDERS", "0 1 2")))
rule = data != "gdt-dairy" || get(ENV, "RANGES", "set") == "rule"
dlba = get(ENV, "DLBA", "no") == "yes"
guard = get(ENV, "GUARD", "no") == "yes"
part = get(ENV, "PART", "all")
with_GP = get(ENV, "GP", "yes") == "yes"
name = get(ENV, "OUT", join(filter(!isempty, [data == "gdt-dairy" ? "" : data, dlba ? "dlba" : "", guard ? "guard" : ""]), "-"))
weightings = dlba ? ["SAA", "Windowing", "Smoothing", "WPF11", "WPF22", "DLBA"] : ["SAA", "Windowing", "Smoothing", "WPF11", "WPF22"]
logrange30(a, b) = exp.(range(log(a), log(b), length = 30))



# Observation i of the VAR(p) is the row predicting x_{t+1} with t = p + i - 1, namely
# (x_{t-p+1}, ..., x_{t+1}), which is the single auction x_i at order 0. WPF11 costs are L1
# distances between observations and WPF22 costs are squared L2 distances over the time between.
observations = Dict((form, p) => [reduce(vcat, X[form][t-p+1:t+1]) for t in p:T-1] for form in forms for p in orders)
costs = Dict((method, form, p) => method == "WPF11" ? [norm(a - b, 1) for a in O, b in O] :
                                                       [i == k ? 0.0 : norm(O[i] - O[k], 2)^2/abs(k - i) for i in eachindex(O), k in eachindex(O)]
             for method in ("WPF11", "WPF22") for ((form, p), O) in observations)

# Ends of the 30 log-spaced values of λ of each WPF by form and order. Each list runs between the
# powers of ten where its weights at the tuning start first keep 5% of the history (or the p J + 2
# rows that the VAR needs if that is fewer) and 90% of the most that they keep at any λ (effective
# sample size over the number of rows). The most is 100% unless some observations are equal, as mass
# moves between equal observations at no cost. Each list also has 0 (all weight on the latest
# observation) and ∞ (equal weights).
kept(w) = sum(w)^2/sum(abs2, w)/length(w)
ranges = Dict{Tuple{String, Int, String}, Tuple{Float64, Float64}}()
for ((method, form, p), C) in costs
        sweep = method == "WPF11" ? exp10.(-3:0.25:7) : exp10.(-3:0.25:12)
        n = tune_start - p
        shares = [(w = max.(interior_point_WPF(view(C, 1:n, 1:n), λ)[2], 0); kept(w/sum(w))) for λ in sweep]
        first_at(level) = (i = findfirst(>=(level), shares); i === nothing ? sweep[end] : sweep[i])
        low, high = exp10(floor(log10(first_at(min(0.05, (p*J + 2)/n))))), exp10(ceil(log10(first_at(0.9*maximum(shares)))))
        ranges[(form, p, method)] = (low, max(high, 10low))

end

# Unless RANGES is rule, GDT orders 1 and 2 use fixed lists.
if !rule
        merge!(ranges, Dict(("logs", 1, "WPF11") => (1e0, 1e3), ("logs", 1, "WPF22") => (1e5, 1e7), ("logs", 2, "WPF11") => (1e2, 1e3), ("logs", 2, "WPF22") => (1e4, 1e6),
                            ("prices", 1, "WPF11") => (1e0, 1e3), ("prices", 1, "WPF22") => (1e4, 1e6), ("prices", 2, "WPF11") => (1e1, 1e3), ("prices", 2, "WPF22") => (1e3, 1e5)))
end

# DLBA parameters. On raw values the radii are multiplied by the power of
# ten nearest the root mean square of the values before the tuning start, which is 10 for GDT.
# The radius of the W2-DRO regression does not change a weighted mean, so order 0 only has the
# ratios ρ/ε.
ratios = [0.0; logrange30(1e-4, 1.0)]
level = exp10(round(log10(sqrt(mean(abs2, reduce(vcat, prices[1:tune_start-1]))))))
radii = Dict("logs" => [0.0; logrange30(1e-2, 1e1)], "prices" => [0.0; logrange30(1e-2*level, 1e1*level)])

# Values of a method's weighting parameter at one form and order.
function parameter_values(method, form, p)

        method == "SAA" && return [Inf]
        method == "Windowing" && return Float64.(unique(ceil.(Int, logrange30(1, T))))
        method == "Smoothing" && return [0.0; logrange30(1e-3, 1.0)]
        method == "DLBA" && return p == 0 ? [(ρ╱ε, 0.0) for ρ╱ε in ratios] : [(ρ╱ε, r) for ρ╱ε in ratios for r in radii[form]]

        part == "all" && return [0.0; logrange30(ranges[(form, p, method)]...); Inf]

        return [logrange30(ranges[(form, p, method)]...)[Dict("low" => 1:15, "high" => 16:30, "middle" => 8:23)[part]]; Inf]
end

# Candidates (form, order, parameter value) that each method is tuned over.
candidates = Dict(method => [(form, p, value) for form in forms for p in (method == "DLBA" ? intersect(orders, [0, 1]) : orders) for value in parameter_values(method, form, p)]
                  for method in weightings)



# DLBA weights of every number of rows and ratio ρ/ε, kept in temp/dairy/dlba-w2-weights.jls between
# runs. Ipopt is not thread safe so the missing ones are solved in separate processes.
if dlba
        include("dlba-w2.jl")
        DLBA_file = "temp/dairy/dlba-w2-weights.jls"
        DLBA_weights = isfile(DLBA_file) ? deserialize(DLBA_file) : Dict{Tuple{Int, Float64}, Vector{Float64}}()
        DLBA_keys = [(n, ρ╱ε) for n in tune_start-1:T-minimum(lengths) for ρ╱ε in ratios if !haskey(DLBA_weights, (n, ρ╱ε))]
        if !isempty(DLBA_keys)
                addprocs(8; exeflags = "--project=$(Base.active_project())")
                @everywhere include(joinpath($(@__DIR__), "../weights.jl"))
                started_DLBA = time()
                merge!(DLBA_weights, Dict(zip(DLBA_keys, pmap(key -> Wp_DRO_weights(2, key...), DLBA_keys))))
                rmprocs(workers())
                serialize(DLBA_file, DLBA_weights)
                @printf("DLBA weights in %.0f s\n", time() - started_DLBA)

        end

end

# Weights on the n = o - p rows available at origin o. A WPF with 0 < λ < ∞ takes its flows into the sink
# from interior_point_WPF_path.
function weights(method, form, p, value, o, flows = nothing)

        n = o - p
        if method == "DLBA"
                w = DLBA_weights[(n, value[1])]
        elseif method == "SAA" || value == Inf
                w = fill(1/n, n)
        elseif method == "Windowing"
                k = min(Int(value), n); w = zeros(n); w[n-k+1:n] .= 1/k
        elseif method == "Smoothing"
                w = (1 - value) .^ ((n - 1):-1:0); w /= sum(w)
        elseif value == 0
                w = [zeros(n - 1); 1.0]
        else
                w = max.(flows, 0); w /= sum(w)
        end

        return w
end
regressors(x, t, p) = [reduce(vcat, [x[t-q] for q in 0:p-1]; init = Float64[]); 1.0]

# Mean forecasts (in published units) at every horizon of lengths from a VAR(p) on that form fitted
# at origin o with weights w (by W2-DRO regression with that radius if it is positive), and the
# largest eigenvalue modulus of its companion matrix. On logs the forecast is the mean over
# trajectories driven by the fit's one-step innovations, each drawn with its row's weight at every
# step. Nothing when fewer than p J + 2 rows carry weight. An order 0 fit only needs one row, and
# with all weight on the latest auction it is the no-change forecast.
function forecasts(form, p, o, w, radius = 0.0)

        x = X[form]
        used = [i for i in eachindex(w) if w[i] > 1e-10]
        length(used) < (p == 0 ? 1 : p*J + 2) && return nothing
        times = used .+ (p - 1); e = w[used]/sum(w[used]); r = sqrt.(w[used])
        Z = stack([regressors(x, t, p) for t in times])'; Y = stack([x[t+1] for t in times])'
        B = radius > 0 ? W2_DRO_fit([regressors(x, t, p)[1:end-1] for t in times], [x[t+1] for t in times], e, radius) : ((r .* Z) \ (r .* Y))'
        ε = stack([x[t+1] - B*regressors(x, t, p) for t in times])
        Φ = p == 0 ? zeros(J, J) : p == 1 ? B[:, 1:J] : [B[:, 1:p*J]; Matrix(1.0I, J*(p - 1), J*(p - 1)) zeros(J*(p - 1), J)]
        lags = [x[o-q] for q in 0:p-1]; Ψ = Matrix(1.0I, size(Φ)...); correction = zeros(J); out = Dict{Int, Vector{Float64}}()
        for h in 1:maximum(lengths)
                z = B*[reduce(vcat, lags; init = Float64[]); 1.0]; p > 0 && (lags = [[z]; lags[1:end-1]])
                if form == "prices"
                        h in lengths && (out[h] = unit .* z)
                        continue
                end

                V = Ψ[1:J, 1:J]*ε
                for j in 1:J; v = V[j, :]; top = maximum(v); correction[j] += top + log(sum(e .* exp.(v .- top))); end
                Ψ = Φ*Ψ
                h in lengths && (out[h] = unit .* exp.(z .+ correction))

        end

        return out, maximum(abs, eigvals(Φ))
end
loss(f, o, L) = all(isfinite, f) ? norm(f - unit .* prices[o+L], 2)^2 : Inf

# Largest move of each series over L periods up to origin o, and the forecast that is issued under
# the guard.
reach = Dict(L => [o > L ? maximum(abs(prices[s+L][j] - prices[s][j]) for s in 1:o-L) : Inf for o in 1:T, j in 1:J] for L in lengths)
issued(f, o, L) = guard ? clamp.(f, unit .* (prices[o] .- reach[L][o, :]), unit .* (prices[o] .+ reach[L][o, :])) : f



# Squared errors of every candidate at every origin from the tuning start, and the eigenvalue
# modulus of its fit. A WPF solves every λ of one form and order together at an origin, which is much
# faster on long histories (see sparse-interior-point-WPF-weights.jl). Other methods fit one candidate
# at a time.
origins = collect(tune_start:T-minimum(lengths))
losses = Dict((L, method) => fill(NaN, T, length(candidates[method])) for L in lengths for method in weightings)
modulus = Dict(method => fill(NaN, T, length(candidates[method])) for method in weightings)
scored = guard ? Dict((L, method) => fill(NaN, T, length(candidates[method])) for L in lengths for method in weightings) : losses
started = time()
together(method) = method in ("WPF11", "WPF22") ? [findall(c -> c[1:2] == (form, p), candidates[method]) for form in forms for p in orders] : [[k] for k in eachindex(candidates[method])]
Threads.@threads :greedy for (o, method, batch) in [(o, method, batch) for o in reverse(origins) for method in weightings for batch in together(method)]

        # Flows into the sink of the WPF candidates of this batch with 0 < λ < ∞.
        solved = [k for k in batch if method in ("WPF11", "WPF22") && 0 < candidates[method][k][3] < Inf]
        flows = Dict{Int, Vector{Float64}}()
        if !isempty(solved)
                form, p, _ = candidates[method][solved[1]]
                merge!(flows, Dict(zip(solved, interior_point_WPF_path(view(costs[(method, form, p)], 1:o-p, 1:o-p), [candidates[method][k][3] for k in solved]))))
        end

        for k in batch
                form, p, value = candidates[method][k]
                w = weights(method, form, p, value, o, get(flows, k, nothing))
                result = method == "DLBA" ? forecasts(form, p, o, w, value[2]) : forecasts(form, p, o, w)
                result === nothing || (modulus[method][o, k] = result[2])
                for L in lengths; o + L <= T && (losses[(L, method)][o, k] = result === nothing ? Inf : loss(result[1][L], o, L)); end
                if guard; for L in lengths; o + L <= T && (scored[(L, method)][o, k] = result === nothing ? Inf : loss(issued(result[1][L], o, L), o, L)); end; end

        end

end
@printf("%s, %d periods %s to %s, tuning from %s, tests from %s; VARs in %.0f s\n", entry.label, T, dates[1], dates[end], dates[tune_start], dates[test_start], time() - started)

# Gaussian process on time for each product, on log prices (mean of the lognormal predictive) and on
# prices, and the no-change forecast.
started = time()
GP = Dict((form, o, j) => Dict{Int, Tuple{Float64, Float64}}() for form in forms for o in origins for j in 1:J)
Threads.@threads :greedy for (form, o, j) in [(form, o, j) for form in forms for o in reverse(origins) for j in 1:J if with_GP]
        GP[(form, o, j)] = gp_on_time([X[form][s][j] for s in 1:o], lengths, per_year)
end
GP_price(form, o, j, L) = !with_GP ? NaN : ((μ, σ²) = GP[(form, o, j)][L]; form == "logs" ? unit*exp(μ + σ²/2) : unit*μ)
GP_losses = Dict(L => fill(NaN, T, length(forms)) for L in lengths)
GP_scored = guard ? Dict(L => fill(NaN, T, length(forms)) for L in lengths) : GP_losses
still = Dict(L => fill(NaN, T) for L in lengths)
for L in lengths, o in tune_start:T-L
        for (k, form) in enumerate(forms); GP_losses[L][o, k] = loss([GP_price(form, o, j, L) for j in 1:J], o, L); end
        if guard; for (k, form) in enumerate(forms); GP_scored[L][o, k] = loss(issued([GP_price(form, o, j, L) for j in 1:J], o, L), o, L); end; end
        still[L][o] = loss(unit .* prices[o], o, L)

end
@printf("GP in %.0f s\n", time() - started)



# Candidate of each method at each test origin. It has the lowest total over the past forecasts that
# have ended, taking the middle of ties. A candidate that cannot be fitted at that origin cannot be
# picked there. Neither can one whose fitted VAR is explosive at that origin (companion eigenvalue
# above 1), unless it has equal weights (as SAA always does) or every candidate left is explosive.
tests = Dict(L => collect(test_start:T-L) for L in lengths)
equal_weights(method, (form, p, value), o) = value == Inf || (method == "Smoothing" && value == 0) || (method == "Windowing" && value >= o - p) || value == (0.0, 0.0)
function pick(L, method, o)

        totals = vec(sum(losses[(L, method)][tune_start:o-L, :], dims = 1))
        totals[isnan.(modulus[method][o, :])] .= Inf
        explosive = [modulus[method][o, k] > 1 && !equal_weights(method, candidates[method][k], o) for k in eachindex(totals)]
        any(isfinite, totals[.!explosive]) && (totals[explosive] .= Inf)
        tied = findall(<=(minimum(totals)*(1 + 1e-12)), totals)

        return tied[(length(tied) + 1) ÷ 2]
end
picks = Dict((L, method) => [pick(L, method, o) for o in tests[L]] for L in lengths for method in weightings)
scores = Dict((L, method) => [scored[(L, method)][o, k] for (o, k) in zip(tests[L], picks[(L, method)])] for L in lengths for method in weightings)

# Form of the Gaussian process, picked in the same way.
GP_picks = Dict(L => [argmin(vec(sum(GP_losses[L][tune_start:o-L, :], dims = 1))) for o in tests[L]] for L in lengths)
for L in lengths
        scores[(L, "GP on time")] = [GP_scored[L][o, k] for (o, k) in zip(tests[L], GP_picks[L])]
        scores[(L, "No change")] = still[L][tests[L]]

end
serialize("temp/dairy/out-gdt-var-tuned-order$(isempty(name) ? "" : "-" * name).jls", (; dates, lengths, candidates, losses, modulus, GP_losses, still, picks, GP_picks, scores, guard, scored, GP_scored))



# Root mean squared error of each method with SAA = 100.
labels = [weightings; with_GP ? ["GP on time"] : String[]; "No change"]
shown_form(form) = form == "prices" ? "raw" : form
shown(label) = label in ("Windowing", "Smoothing", "No change") ? lowercase(label) : label
relative(L, label) = 100*sqrt(sum(scores[(L, label)])/sum(scores[(L, "SAA")]))
months(L) = (m = 12L/per_year; isinteger(m) ? string(Int(m)) : @sprintf("%.1f", m))
@printf("\n%s, %s, order (%s) and form (%s) tuned with each method's parameter%s\nroot mean squared error at the horizon, SAA = 100, * best\n%-14s", entry.label, entry.frequency, join(orders, ", "), join(shown_form.(forms), ", "),
        guard ? ", guard on wild forecasts" : "", "months ahead")
for L in lengths; @printf(" %7s", months(L)); end; println()
for label in labels
        @printf("%-14s", shown(label))
        for L in lengths; x = relative(L, label); @printf(" %6.1f%s", x, x <= minimum(relative(L, l) for l in labels) + 1e-9 ? "*" : " "); end
        println()

end

# Each WPF against SAA and against the best other method on the same test forecasts, by the paired t
# of the differences in squared error (other minus WPF, so above 2 means WPF is significantly better).
paired_t(d) = mean(d)/(std(d)/sqrt(length(d)))
others = [label for label in labels if !startswith(label, "WPF")]
println("\npaired t of each WPF against SAA and against the best other method (above 2: WPF significantly better)")
for method in ("WPF11", "WPF22"), L in lengths
        best = others[argmin([relative(L, label) for label in others])]
        @printf("  %4s months: %s %5.1f, against SAA t %+5.2f, against %-10s %5.1f t %+5.2f\n", months(L), method, relative(L, method),
                paired_t(scores[(L, "SAA")] - scores[(L, method)]), shown(best), relative(L, best), paired_t(scores[(L, best)] - scores[(L, method)]))
end
@printf("\nforecasts per horizon: %s\n", join(["$(months(L)) months $(length(tests[L]))" for L in lengths], ", "))



# Share of the test forecasts at which each method picked each form and order.
println("\npicked form and order (% of test forecasts). Order 0 gives the same forecast in both forms for every method but the WPFs")
shown_picks(picked) = join([@sprintf("%9.0f", 100*mean(==((form, p)), picked)) for form in forms for p in orders])
for L in lengths
        @printf("%4s months    %s\n", months(L), join([@sprintf("%9s", "$(shown_form(form)) $p") for form in forms for p in orders]))
        for method in weightings
                picked = [candidates[method][k][1:2] for k in picks[(L, method)]]
                @printf("  %-12s%s\n", shown(method), shown_picks(picked))
        end
        with_GP && @printf("  %-12s%s\n", "GP on time", join(["$(shown_form(form)) $(round(Int, 100*mean(GP_picks[L] .== k)))" for (k, form) in enumerate(forms)], ", "))

end
println("\nexplosive fits (companion eigenvalue above 1) among the picked candidates at the test forecasts, by horizon")
for method in weightings
        @printf("  %-12s%s\n", shown(method), join([string(count(i -> modulus[method][tests[L][i], picks[(L, method)][i]] > 1, eachindex(tests[L]))) for L in lengths], " "))
end
