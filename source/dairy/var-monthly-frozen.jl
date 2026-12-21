using CSV, LinearAlgebra, Statistics, Printf, Serialization
BLAS.set_num_threads(1)

include("../interior-point-WPF-weights.jl")

# Monthly GDT, weighted VAR(1) on log prices, one month ahead, squared L2 loss: WPF weights with a frozen penalty λ_t on each shift
# between consecutive pairs. The last x shifts are open and share one λ, tuned each month by re-predicting the last x forecasts with
# the frozen values as they are now (middle of ties); then the shift leaving the open window is frozen at that λ. Freezing starts
# once x forecasts have been tuned on, when all older shifts take the current λ. Compared with one constant λ tuned on all past
# forecasts or on the last x. WPF11 moves mass from pair i to j at L1 distance times the smallest λ_t between them, WPF22 at
# squared L2 distance over Σ 1/λ_t. Design 25/25/50 as in var-monthly-error.jl.
# LAST=May-26 julia -t 16 source/dairy/var-monthly-frozen.jl

products = [:AMF, :BUT, :BMP, :SMP, :WMP]
rows = [row for row in CSV.File("data/dairy-prices-twice-monthly.csv") if row.Auction == 1]
last_date = get(ENV, "LAST", "May-26"); rows = rows[1:findfirst(row -> String(row.Date) == last_date, rows)]
X = [log.(Float64.([getproperty(row, product) for product in products])/1000) for row in rows]
dates = [String(row.Date) for row in rows]
T, J = length(X), length(products)
month_number(date) = findfirst(==(date[1:3]), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
season = [2000 + parse(Int, date[end-1:end]) - (month_number(date) < 6 ? 1 : 0) for date in dates]
tune_start, test_start = ceil(Int, T/4) + 1, T ÷ 2 + 1
xs = [12, 24, 36]

pairs = [[X[t]; X[t+1]] for t in 1:T-1]
D1 = [norm(a - b, 1) for a in pairs, b in pairs]
D2 = [norm(a - b, 2)^2 for a in pairs, b in pairs]
logrange30(a, b) = exp.(range(log(a), log(b), length = 30))
grids = Dict("WPF11" => [logrange30(1, 1e3); 1e6], "WPF22" => [logrange30(1, 1e5); 1e8])     # the last value gives equal weights
failures = Threads.Atomic{Int}(0)

# Weights on pairs 1, ..., N for the shift penalties λ[1], ..., λ[N - 1].
function varying_weights(m, λ)

        N = length(λ) + 1; C = zeros(N, N)
        for i in 1:N-1
                small, total = Inf, 0.0
                for j in i+1:N
                        small = min(small, λ[j-1]); total += 1/λ[j-1]
                        C[i, j] = C[j, i] = m == "WPF11" ? D1[i, j]*small : D2[i, j]/total
                end
        end
        for ρ in (1e-10, 1e-7), tolerance in (1e-10, 1e-8, 1e-6)
                try; e = max.(interior_point_WPF(C, 1.0; tolerance = tolerance, ρ = ρ)[2], 0); return e/sum(e); catch; end
        end
        Threads.atomic_add!(failures, 1)

        return fill(1/N, N)
end

# One-month squared error of the VAR(1) fitted at origin o with weights e on the pairs 1, ..., o - 1 (Inf on fewer than 7 pairs).
function outcome(e, o)

        rows = [t for t in 1:o-1 if e[t] > 1e-10]
        length(rows) < J + 2 && return Inf
        Z = stack([[X[t]; 1.0] for t in rows])'; Y = stack([X[t+1] for t in rows])'; r = sqrt.(e[rows])
        B = ((r .* Z) \ (r .* Y))'
        x = B*[X[o]; 1.0]

        return all(isfinite, x) ? sum(abs2, x - X[o+1]) : Inf
end
middle(totals) = (tied = findall(<=(minimum(totals)*(1 + 1e-12)), totals); tied[(length(tied) + 1) ÷ 2])

origins = tune_start:T-1
plain = Dict(o => outcome(fill(1/(o - 1), o - 1), o) for o in origins)
still = Dict(o => sum(abs2, X[o] - X[o+1]) for o in origins)
started = time()
constant = Dict(m => fill(Inf, T, length(grids[m])) for m in keys(grids))
Threads.@threads :greedy for (m, o, k) in [(m, o, k) for m in keys(grids) for o in origins for k in eachindex(grids[m])]
        constant[m][o, k] = outcome(varying_weights(m, fill(grids[m][k], o - 2)), o)
end
@printf("%s, %d months %s to %s, tests from %s; constant λ in %.0f s\n", last_date, T, dates[1], dates[end], dates[test_start], time() - started)

scores = Dict{Tuple{String, String, Int}, Vector{Float64}}(); frozen_at_end = Dict()
for m in ("WPF11", "WPF22"), x in xs
        g = grids[m]; K = length(g)
        A = constant[m]
        scores[(m, "all", x)] = [A[o, middle(vec(sum(A[tune_start:o-1, :], dims = 1)) .+ 0)] for o in origins]
        scores[(m, "window", x)] = [A[o, middle(vec(sum(A[max(tune_start, o - x):o-1, :], dims = 1)) .+ 0)] for o in origins]
        frozen = zeros(Int, T); out = fill(NaN, length(origins)); t0 = time()
        for (i, o) in enumerate(origins)
                past = max(tune_start, o - x):o-1
                totals = zeros(K)
                Threads.@threads :greedy for k in 1:K
                        totals[k] = sum((outcome(varying_weights(m, g[[frozen[c] == 0 ? k : frozen[c] for c in 1:e-2]]), e) for e in past); init = 0.0)
                end
                pick = middle(totals)
                out[i] = outcome(varying_weights(m, g[[frozen[c] == 0 ? pick : frozen[c] for c in 1:o-2]]), o)
                if o - tune_start >= x; for c in 1:o-1-x; frozen[c] == 0 && (frozen[c] = pick); end; end
        end
        scores[(m, "frozen", x)] = out; frozen_at_end[(m, x)] = copy(frozen)
        @printf("  %s frozen, open %d months: %.0f s\n", m, x, time() - t0)
end
@printf("solver failures %d\n", failures[])
serialize("temp/dairy/out-var-monthly-frozen-$last_date.jls", (; dates, origins, test_start, grids, constant, scores, frozen_at_end, plain, still))

tests = [i for (i, o) in enumerate(origins) if o >= test_start]
base = mean(plain[o] for o in origins[tests])
function versus(V, U)

        z = [season[o+1] for o in origins[tests]]; d = [mean(V[z .== y]) - mean(U[z .== y]) for y in unique(z)]

        return @sprintf("t %+.1f, %d/%d", mean(d)/(std(d)/sqrt(length(d))), count(<(0), d), length(d))
end
@printf("\none month ahead, squared L2 error of the log prices, plain VAR(1) = 100, %d forecasts\n%-30s", length(tests), "open / tuning window (months)")
for x in xs; @printf("  %22d", x); end; println()
P = [plain[o] for o in origins[tests]]
for m in ("WPF11", "WPF22"), (kind, label) in [("all", "constant λ, all past"), ("window", "constant λ, last x"), ("frozen", "frozen λ_t, open x")]
        @printf("%-30s", "VAR(1) $m $label")
        for x in xs; V = scores[(m, kind, x)][tests]; @printf("  %6.1f (%-14s)", 100*mean(V)/base, versus(V, P)); end
        println()
end
@printf("%-30s  %6.1f\n", "no change", 100*mean(still[o] for o in origins[tests])/base)
println("\nfrozen vs constant λ on the same window (t over seasons, seasons frozen better)")
for m in ("WPF11", "WPF22")
        @printf("%-30s", m); for x in xs; @printf("  %-22s", versus(scores[(m, "frozen", x)][tests], scores[(m, "window", x)][tests])); end; println()
end
println("\nfrozen λ_t at the end by year of the shift (median of the shifts)")
for m in ("WPF11", "WPF22"), x in xs
        f = frozen_at_end[(m, x)]; years = sort(unique(season[c+2] for c in 1:T-2 if f[c] > 0))
        @printf("%s open %d: %s\n", m, x, join([@sprintf("%d %.3g", y, median(grids[m][f[c]] for c in 1:T-2 if f[c] > 0 && season[c+2] == y)) for y in years], ", "))
end
