using CSV, LinearAlgebra, Statistics, Printf, Serialization, Random, Distributions, Distributed
BLAS.set_num_threads(1)

include("../interior-point-WPF-weights.jl")

# GDT prices of the five products at every fortnightly auction, weighted VAR(1) and VAR(2) on log prices, forecasts 1 to 36 months
# ahead scored by the squared L2 error in $/t at that horizon, reported as root mean squared error relative to the plain VAR(1). The
# forecast price is the mean over trajectories driven by the fit's one-step innovations, each drawn with its observation's weight at
# every step (the mean of exp factorises over the steps). Weights are on the VAR's observations, (x_t, x_{t+1}) for VAR(1) and
# (x_{t-1}, x_t, x_{t+1}) for VAR(2): equal (the plain VAR), windowing, smoothing, WPF11, WPF22. Design 25/25/50, each method tuned
# on all past forecasts that have ended (middle of ties); a value whose fit is explosive at that date cannot be picked there.
# julia -t 16 source/dairy/gdt-var-forecast.jl, with the options below set by environment variables (README.md lists the runs).

products = [:AMF, :BUT, :BMP, :SMP, :WMP]
rows = collect(CSV.File("data/dairy-prices-twice-monthly.csv"))[7:end]
model = get(ENV, "MODEL", "logs")                                     # logs: VARs on log prices; prices: VARs on prices in $1,000/t
X = [(x = Float64.([getproperty(row, product) for product in products])/1000; model == "prices" ? x : log.(x)) for row in rows]
dates = ["$(row.Date) $(row.Auction)" for row in rows]
T, J = length(X), length(products)
month_number(date) = findfirst(==(date[1:3]), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
season = [2000 + parse(Int, String(row.Date)[end-1:end]) - (month_number(String(row.Date)) < 6 ? 1 : 0) for row in rows]
tune_start, test_start = ceil(Int, T/4) + 1, T ÷ 2 + 1

# Options. HORIZONS in auctions ahead (two a month). COSTS scaled divides each WPF cost matrix by its median before tuning starts.
# RANGES sets the 30-value λ lists of VAR(1) WPF11, VAR(1) WPF22, VAR(2) WPF11 and VAR(2) WPF22 (two ends each). STABLE yes stops
# a value whose fit is explosive at that date from being picked there (both prints the tables without and with this). SE seasons adds
# standard errors over 2,000 resamples of the test seasons, and TESTS all adds Diebold-Mariano and season t statistics. DLBA yes
# adds DLBA W2 to the VAR(1) as in the paper's dairy code: Wp_DRO_weights with ρ/ε in 0 and 30 values from 1e-4 to 1, and the W2-DRO regression
# with radius 0 and 30 values from 1e-2 to 10 on log prices (1e-1 to 100 on prices), from where the radius starts to shrink the
# fitted VAR to where it leaves almost none of its dynamics. Both parameters are tuned together.
lengths = parse.(Int, split(get(ENV, "HORIZONS", "2 12 24 36 48 60 72")))
scaled = get(ENV, "COSTS", "raw") == "scaled"
stability = Dict("yes" => [true], "no" => [false], "both" => [false, true])[get(ENV, "STABLE", "yes")]
season_errors = get(ENV, "SE", "none") == "seasons"
all_tests = get(ENV, "TESTS", "simple") == "all"
dlba = get(ENV, "DLBA", "no") == "yes"
name = get(ENV, "OUT", (model == "prices" ? "prices" : "") * (dlba ? (model == "prices" ? "-dlba" : "dlba") : ""))

logrange30(a, b) = exp.(range(log(a), log(b), length = 30))
weightings = ["Equal", "Windowing", "Smoothing", "WPF11", "WPF22"]
# WPF lists run in powers of ten, for each WPF and VAR order: from where its fits (nearly) stop exploding to where its weights are
# about equal. WPF11 VAR(1) keeps 1 to 1e3 as before.
grids = Dict{Tuple{Int, String}, Vector}((p, "Equal") => [Inf] for p in (1, 2))
for p in (1, 2)
        grids[(p, "Windowing")] = Float64.(unique(ceil.(Int, logrange30(1, T))))
        grids[(p, "Smoothing")] = [0.0; logrange30(1e-3, 1.0)]
end
# On prices each list covers about the same shares of observations kept as on log prices.
ranges = model == "prices" ? Dict((1, "WPF11") => (1, 1e3), (1, "WPF22") => (1e4, 1e6), (2, "WPF11") => (10, 1e3), (2, "WPF22") => (1e3, 1e5)) :
                             Dict((1, "WPF11") => (1, 1e3), (1, "WPF22") => (1e5, 1e7), (2, "WPF11") => (1e2, 1e3), (2, "WPF22") => (1e4, 1e6))
if haskey(ENV, "RANGES")
        ends = parse.(Float64, split(ENV["RANGES"]))
        ranges = Dict(key => (ends[2i-1], ends[2i]) for (i, key) in enumerate([(1, "WPF11"), (1, "WPF22"), (2, "WPF11"), (2, "WPF22")]))
end
for ((p, m), (a, b)) in ranges; grids[(p, m)] = [0.0; logrange30(a, b); Inf]; end
if dlba
        include("dlba-w2.jl")
        push!(weightings, "DLBA W2")
        radii = model == "prices" ? [0.0; logrange30(1e-1, 1e2)] : [0.0; logrange30(1e-2, 1e1)]
        grids[(1, "DLBA W2")] = [(ρ╱ε, r) for ρ╱ε in [0.0; logrange30(1e-4, 1.0)] for r in radii]
end

# Observation i of the VAR(p) is the row predicting x_{t+1}, t = p + i - 1: (x_{t-p+1}, ..., x_{t+1}).
observations = Dict(p => [reduce(vcat, X[t-p+1:t+1]) for t in p:T-1] for p in (1, 2))
costs = Dict((m, p) => m == "WPF11" ? [norm(a - b, 1) for a in O, b in O] :
                                       [i == k ? 0.0 : norm(O[i] - O[k], 2)^2/abs(k - i) for i in eachindex(O), k in eachindex(O)]
             for m in ("WPF11", "WPF22") for (p, O) in observations)
scaled && for ((m, p), C) in costs; n = tune_start - 1 - p; C ./= median([C[i, j] for j in 2:n for i in 1:j-1]); end

# DLBA weights of every number of rows and ρ/ε. Ipopt is not thread safe so they are solved in separate processes.
if dlba
        addprocs(8; exeflags = "--project=$(Base.active_project())")
        @everywhere include(joinpath($(@__DIR__), "../weights.jl"))
        keys_DLBA = [(o - 1, ρ╱ε) for o in tune_start:T-minimum(lengths) for ρ╱ε in unique(first.(grids[(1, "DLBA W2")]))]
        started_DLBA = time()
        DLBA_weights = Dict(zip(keys_DLBA, pmap(key -> Wp_DRO_weights(2, key...), keys_DLBA)))
        rmprocs(workers())
        @printf("DLBA weights in %.0f s\n", time() - started_DLBA)
end

# Weights on the rows t = p, ..., o - 1 available at origin o, as a vector over t = 1, ..., o - 1.
function weights(m, p, value, o)

        n = o - p
        if m == "DLBA W2"
                w = DLBA_weights[(n, value[1])]
        elseif m == "Equal" || value == Inf
                w = fill(1/n, n)
        elseif m == "Windowing"
                k = min(Int(value), n); w = zeros(n); w[n-k+1:n] .= 1/k
        elseif m == "Smoothing"
                w = (1 - value) .^ ((n - 1):-1:0); w /= sum(w)
        elseif value == 0
                w = [zeros(n - 1); 1.0]
        else
                w = max.(interior_point_WPF(view(costs[(m, p)], 1:n, 1:n), value)[2], 0); w /= sum(w)
        end

        return [zeros(p - 1); w]
end
regressors(t, p) = [reduce(vcat, [X[t-q] for q in 0:p-1]); 1.0]

# Mean price forecasts ($/t) at every horizon of lengths from a VAR(p) fitted at origin o with weights e (by W2-DRO regression
# with that radius if it is positive), and the largest eigenvalue modulus of its companion matrix. Nothing when fewer than p J + 2
# rows carry weight.
function forecasts(e, p, o, radius = 0.0)

        used = [t for t in p:o-1 if e[t] > 1e-10]
        length(used) < p*J + 2 && return nothing
        Z = stack([regressors(t, p) for t in used])'; Y = stack([X[t+1] for t in used])'; r = sqrt.(e[used])
        B = radius > 0 ? W2_DRO_fit([regressors(t, p)[1:end-1] for t in used], [X[t+1] for t in used], e[used]/sum(e[used]), radius) : ((r .* Z) \ (r .* Y))'
        w = e[used]/sum(e[used]); ε = stack([X[t+1] - B*regressors(t, p) for t in used])
        Φ = p == 1 ? B[:, 1:J] : [B[:, 1:p*J]; Matrix(1.0I, J*(p - 1), J*(p - 1)) zeros(J*(p - 1), J)]
        lags = [X[o-q] for q in 0:p-1]; Ψ = Matrix(1.0I, p*J, p*J); correction = zeros(J); out = Dict{Int, Vector{Float64}}()
        for h in 1:maximum(lengths)
                x = B*[reduce(vcat, lags); 1.0]; lags = [[x]; lags[1:end-1]]
                if model == "prices"
                        h in lengths && (out[h] = 1000 .* x)      # linear in the innovations, whose weighted mean is zero
                        continue
                end
                V = Ψ[1:J, 1:J]*ε
                for j in 1:J; v = V[j, :]; top = maximum(v); correction[j] += top + log(sum(w .* exp.(v .- top))); end
                Ψ = Φ*Ψ
                h in lengths && (out[h] = 1000 .* exp.(x .+ correction))
        end

        return out, maximum(abs, eigvals(Φ))
end
price(t) = model == "prices" ? 1000 .* X[t] : 1000 .* exp.(X[t])
loss(f, o, L) = all(isfinite, f) ? norm(f - price(o + L), 2)^2 : Inf

methods = [(p, m) for p in (1, 2) for m in weightings if haskey(grids, (p, m))]
losses = Dict((L, p, m) => fill(NaN, T, length(grids[(p, m)])) for L in lengths for (p, m) in methods)
radius = Dict((p, m) => fill(NaN, T, length(grids[(p, m)])) for (p, m) in methods)
still = Dict(L => fill(NaN, T) for L in lengths)
started = time()
Threads.@threads :greedy for (o, p, m, k) in [(o, p, m, k) for o in reverse(collect(tune_start:T-minimum(lengths))) for (p, m) in methods for k in eachindex(grids[(p, m)])]
        value = grids[(p, m)][k]
        result = m == "DLBA W2" ? forecasts(weights(m, p, value, o), p, o, value[2]) : forecasts(weights(m, p, value, o), p, o)
        result === nothing || (radius[(p, m)][o, k] = result[2])
        for L in lengths; o + L <= T && (losses[(L, p, m)][o, k] = result === nothing ? Inf : loss(result[1][L], o, L)); end
end
for L in lengths, o in tune_start:T-L; still[L][o] = loss(price(o), o, L); end
@printf("%d auctions %s to %s, tuning from %s, tests from %s; in %.0f s\n", T, dates[1], dates[end], dates[tune_start], dates[test_start], time() - started)
serialize("temp/dairy/out-gdt-var-forecast$(isempty(name) ? "" : "-" * name).jls", (; dates, grids, methods, lengths, losses, radius, still))

# Each method's value at each test origin: lowest total over the past forecasts that have ended, middle of ties. A value whose fitted
# VAR is explosive at that origin (companion eigenvalue above 1) cannot be picked there; equal weights always can.
tests = Dict(L => collect(test_start:T-L) for L in lengths)
function pick(L, p, m, o, stable)

        totals = vec(sum(losses[(L, p, m)][tune_start:o-L, :], dims = 1))
        stable && (totals[[radius[(p, m)][o, k] > 1 && grids[(p, m)][k] != Inf && m != "Equal" for k in eachindex(totals)]] .= Inf)
        tied = findall(<=(minimum(totals)*(1 + 1e-12)), totals)

        return tied[(length(tied) + 1) ÷ 2]
end
labels = [((p, m), m == "Equal" ? "VAR($p)" : "VAR($p) $(m in ("Windowing", "Smoothing") ? lowercase(m) : m)") for (p, m) in methods]
labels = [labels; [((0, "No change"), "no change")]]
months(L) = L % 2 == 0 ? string(L ÷ 2) : string(L/2)
wpf = [(key, label) for (key, label) in labels if occursin("WPF", label)]; others = [(key, label) for (key, label) in labels if !occursin("WPF", label)]
paired_t(d) = mean(d)/(std(d)/sqrt(length(d)))

# Diebold-Mariano t statistic of the paired differences d (Newey-West variance over L - 1 lags, as forecasts L auctions ahead
# overlap) and the t statistic of their season means, with the seasons where d is negative.
function overlap_tests(L, d)

        n = length(d); c = d .- mean(d)
        γ(k) = sum(c[1+k:n] .* c[1:n-k])/n
        variance = γ(0) + 2*sum((1 - k/L)*γ(k) for k in 1:L-1; init = 0.0)
        variance > 0 || (variance = γ(0))
        z = [season[o+1] for o in tests[L]]; D = [mean(d[z .== y]) for y in unique(z)]

        return mean(d)/sqrt(variance/n), paired_t(D), count(<(0), D), length(D)
end

# Root mean squared error relative to the plain VAR(1), and its standard error over 2,000 resamples of the test seasons.
function relative(L, key)

        V, P = scores[(L, key...)], scores[(L, 1, "Equal")]
        season_errors || return (100*sqrt(sum(V)/sum(P)), NaN)
        z = [season[o+1] for o in tests[L]]; years = unique(z); members = [findall(==(y), z) for y in years]
        draws = [(i = reduce(vcat, members[rand(1:length(years), length(years))]); sqrt(sum(V[i])/sum(P[i]))) for _ in 1:2000]

        return 100*sqrt(sum(V)/sum(P)), 100*std(draws)
end

for stable in stability
        global picks = Dict((L, p, m) => [pick(L, p, m, o, stable) for o in tests[L]] for L in lengths for (p, m) in methods)
        global scores = Dict((L, p, m) => [losses[(L, p, m)][o, k] for (o, k) in zip(tests[L], picks[(L, p, m)])] for L in lengths for (p, m) in methods)
        for L in lengths; scores[(L, 0, "No change")] = still[L][tests[L]]; end
        Random.seed!(1)
        table = Dict((L, key) => relative(L, key) for L in lengths for (key, _) in labels)
        @printf("\nGDT fortnightly, VARs on %s, root mean squared error in \$/t at the horizon, plain VAR(1) = 100%s, * best%s\n%-20s", model == "prices" ? "prices" : "log prices",
                season_errors ? " (standard error over test seasons)" : "", length(stability) > 1 ? (stable ? "; explosive fits cannot be picked" : "; any value can be picked") : "", "months ahead")
        for L in lengths; season_errors ? @printf(" %12s", months(L)) : @printf(" %7s", months(L)); end; println()
        for (key, label) in labels
                @printf("%-20s", label)
                for L in lengths
                        x, se = table[(L, key)]; best = minimum(table[(L, k)][1] for (k, _) in labels); mark = x <= best + 1e-9 ? "*" : " "
                        season_errors ? @printf(" %5.1f%s(%4.1f)", x, mark, se) : @printf(" %6.1f%s", x, mark)
                end
                println()
        end

        # Best WPF method, and VAR(1) WPF11, against the best other method on the same test forecasts: mean of the paired differences in
        # squared error (other minus WPF) over its standard error, so above 2 means WPF is significantly better.
        for (title, choose) in [("best WPF method", L -> wpf[argmin([table[(L, k)][1] for (k, _) in wpf])]), ("VAR(1) WPF11", L -> ((1, "WPF11"), "VAR(1) WPF11"))]
                @printf("\n%s against the best other method, paired t (above 2: WPF significantly better)%s:\n", title, all_tests ? ", Diebold-Mariano and season t" : "")
                for L in lengths
                        (bw, lw) = choose(L); (bo, lo) = others[argmin([table[(L, k)][1] for (k, _) in others])]
                        d = scores[(L, bo...)] - scores[(L, bw...)]
                        @printf("  %2s months: %-14s %5.1f against %-18s %5.1f   t %+5.2f", months(L), lw, table[(L, bw)][1], lo, table[(L, bo)][1], paired_t(d))
                        all_tests && (r = overlap_tests(L, -d); @printf(", Diebold-Mariano %+5.2f, seasons %+5.2f, seasons won %d of %d", -r[1], -r[2], r[3], r[4]))
                        println()
                end
        end
        @printf("\nforecasts per horizon: %s; seasons %d to %d\n", join(["$(months(L)) months $(length(tests[L]))" for L in lengths], ", "), season[test_start+1], season[T])
        println("explosive fits (companion eigenvalue above 1) among the picked values at the test forecasts, by horizon:")
        for (p, m) in methods
                @printf("  %-20s %s\n", "VAR($p) $m", join([string(count(i -> radius[(p, m)][tests[L][i], picks[(L, p, m)][i]] > 1, eachindex(tests[L]))) for L in lengths], " "))
        end
        println("picked λ at the test forecasts by horizon: median, and share at the bottom or top of the 30 values (or at 0 or ∞)")
        for (p, m) in methods
                startswith(m, "WPF") || continue
                g = grids[(p, m)]
                @printf("  %-14s %s\n", "VAR($p) $m", join([(k = picks[(L, p, m)]; @sprintf("%s: %.3g, bottom %.0f%% top %.0f%% 0 %.0f%% ∞ %.0f%%", months(L), median(g[k]), 100*mean(k .== 2), 100*mean(k .== 31), 100*mean(k .== 1), 100*mean(k .== 32))) for L in lengths], "; "))
        end
end
