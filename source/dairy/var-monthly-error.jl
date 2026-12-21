using CSV, LinearAlgebra, Statistics, Printf, Serialization
BLAS.set_num_threads(1)

include("../interior-point-WPF-weights.jl")

# Monthly GDT (first auction of each month, five products, log prices), weighted VAR(1) as in the paper, 1 to 6 months ahead, no band.
# Each method's weights on the pairs (x_t, x_{t+1}) fit the VAR(1) by weighted least squares; the forecast is its iterated mean path
# and the loss the squared L2 norm of the error over the five products (as in the paper's dairy code), averaged over months 1, ..., L
# (or month L only). Weights: SAA (the plain VAR(1)),
# windowing, smoothing, WPF11, WPF22; rivals the plain VAR(2) and no change. Design 25/25/50, 30-value lists, each method tuned on
# its own loss (middle of ties). Fits on fewer than 7 weighted pairs cost Inf.
# julia -t 16 source/dairy/var-monthly-error.jl

products = [:AMF, :BUT, :BMP, :SMP, :WMP]
frequency = get(ENV, "FREQ", "monthly")                               # monthly: first auction of each month; fortnightly: every auction from Sept-10 as in band-design.jl
rows = frequency == "monthly" ? [row for row in CSV.File("data/dairy-prices-twice-monthly.csv") if row.Auction == 1] :
                                collect(CSV.File("data/dairy-prices-twice-monthly.csv"))[7:end]
haskey(ENV, "LAST") && (rows = rows[1:findfirst(row -> String(row.Date) == ENV["LAST"], rows)])   # e.g. LAST=May-24
window = parse(Int, get(ENV, "WINDOW", "0"))                          # months of past forecasts to tune on; 0 = all since tuning began
X = [log.(Float64.([getproperty(row, product) for product in products])/1000) for row in rows]
dates = [String(row.Date) for row in rows]
T, J = length(X), length(products)
month_number(date) = findfirst(==(date[1:3]), ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
season = [2000 + parse(Int, date[end-1:end]) - (month_number(date) < 6 ? 1 : 0) for date in dates]
tune_start, test_start = ceil(Int, T/4) + 1, T ÷ 2 + 1
lengths = parse.(Int, split(get(ENV, "LENGTHS", "1 2 3 4 5 6")))

pairs = [[X[t]; X[t+1]] for t in 1:T-1]
costs = Dict("WPF11" => [norm(a - b, 1) for a in pairs, b in pairs],
             "WPF22" => [i == k ? 0.0 : norm(pairs[i] - pairs[k], 2)^2/abs(k - i) for i in eachindex(pairs), k in eachindex(pairs)])
logrange30(a, b) = exp.(range(log(a), log(b), length = 30))
methods = [("SAA", [Inf]),
           ("Windowing", Float64.(unique(ceil.(Int, logrange30(1, T))))),
           ("Smoothing", [0.0; logrange30(1e-3, 1.0)]),
           ("WPF11", [0.0; logrange30(1, 1e3); Inf]),
           ("WPF22", haskey(ENV, "WPF22_RANGE") ? [0.0; logrange30(parse.(Float64, split(ENV["WPF22_RANGE"], ","))...); Inf] : [0.0; logrange30(1, 1e5); Inf])]   # WPF22_RANGE=1e5,1e7: 0, 30 values in that range and ∞
function pair_weights(m, value, o)

        N = o - 1
        (m == "SAA" || value == Inf) && return fill(1/N, N)
        m == "Windowing" && (k = min(Int(value), N); e = zeros(N); e[N-k+1:N] .= 1/k; return e)
        m == "Smoothing" && (e = (1 - value) .^ ((N - 1):-1:0); return e/sum(e))
        value == 0 && return [zeros(N - 1); 1.0]
        e = max.(interior_point_WPF(view(costs[m], 1:N, 1:N), value)[2], 0)

        return e/sum(e)
end
ess(w) = sum(w)^2/sum(abs2, w)
@printf("%d steps %s to %s, tests from %s; effective pairs at the first test (of %d) at the largest finite λ: WPF11 %.0f, WPF22 %.0f\n", T, dates[1], dates[end],
        dates[test_start], test_start - 1, ess(pair_weights("WPF11", 1e3, test_start)), ess(pair_weights("WPF22", 1e5, test_start)))

# Mean path x̂_{o+1}, ..., x̂_{o+L} of a VAR(p) fitted with weights e on the transitions into auctions 2, ..., o.
function mean_path(e, p, o, L)

        rows = [t for t in p:o-1 if e[t] > 1e-10]
        length(rows) < p*J + 2 && return nothing
        Z = stack([[reduce(vcat, [X[t-q] for q in 0:p-1]); 1.0] for t in rows])'; Y = stack([X[t+1] for t in rows])'; r = sqrt.(e[rows])
        B = ((r .* Z) \ (r .* Y))'
        lags = [X[o-q] for q in 0:p-1]; path = Vector{Vector{Float64}}()
        for h in 1:L; x = B*[reduce(vcat, lags); 1.0]; push!(path, x); lags = [[x]; lags[1:end-1]]; end
        if innovation_mean
                # Mean price over all trajectories driven by the fit's one-step innovations: each innovation is drawn independently
                # at every step with its pair's weight, so the mean of exp factorises over the steps. The innovation k steps back
                # reaches the forecast through Ψ_k, the top-left block of the k-th power of the companion matrix.
                used = [t for t in p:o-1 if e[t] > 1e-10]; w = e[used]/sum(e[used])
                ε = stack([X[t+1] - B*[reduce(vcat, [X[t-q] for q in 0:p-1]); 1.0] for t in used])
                Φ = p == 1 ? B[:, 1:J] : [B[:, 1:p*J]; Matrix(1.0I, J*(p - 1), J*(p - 1)) zeros(J*(p - 1), J)]
                Ψ = Matrix(1.0I, p*J, p*J); correction = zeros(J)
                for h in 1:L
                        V = Ψ[1:J, 1:J]*ε
                        for j in 1:J; v = V[j, :]; top = maximum(v); correction[j] += top + log(sum(w .* exp.(v .- top))); end
                        all(isfinite, correction) || return nothing
                        path[h] = path[h] .+ correction
                        Ψ = Φ*Ψ
                end
        end
        if scenario_mean
                # Mean price over the scenario paths: the mean path plus each past error path x_{s+h} - m_h(x_s), weighted by the
                # weight of its last pair. Adding log of the weighted mean of exp(error) to the log path gives that mean price.
                starts = collect(p:o-1)
                S = reduce(hcat, [reduce(vcat, [X[s-q] for q in 0:p-1]) for s in starts])
                for h in 1:L
                        M = B*[S; ones(1, size(S, 2))]
                        valid = [i for (i, s) in enumerate(starts) if s + h <= o && e[s+h-1] > 0]
                        isempty(valid) && return nothing
                        w = [e[starts[i]+h-1] for i in valid]
                        c = sum(w[k] .* exp.(X[starts[i]+h] - M[:, i]) for (k, i) in enumerate(valid))/sum(w)
                        all(isfinite, c) || return nothing
                        path[h] = path[h] .+ log.(c)
                        S = p == 1 ? M : [M; S[1:end-J, :]]
                end
        end

        return path
end
score = get(ENV, "SCORE", "path")                                    # path: mean over months 1..L; end: month L only
prices = get(ENV, "PRICES", "logs")                                   # dollars: score and tune on $/t, the log forecast turned back into a price
level(x) = prices == "dollars" ? 1000 .* exp.(x) : x
scenario_mean = prices == "dollars" && get(ENV, "MEAN", "path") == "scenarios"
innovation_mean = prices == "dollars" && get(ENV, "MEAN", "path") == "innovations"   # innovations: mean price over trajectories simulated with the weighted one-step innovations   # scenarios: score the mean price over the scenario paths, not the price of the mean log path
norm_order = get(ENV, "LOSS", "L2") == "L1" ? 1 : 2                     # L1: squared L1 norm of the error instead (tried and dropped)
loss(path, o, L) = path === nothing || !all(x -> all(isfinite, x), path) ? Inf : mean(norm(level(path[h]) - level(X[o+h]), norm_order)^2 for h in (score == "end" ? (L:L) : (1:L)))   # squared L2 norm, as in the paper

names = [first.(methods); "VAR(2)"; "no change"]
losses = Dict((L, m) => fill(NaN, T, m in ("VAR(2)", "no change") ? 1 : length(grid)) for L in lengths for (m, grid) in [methods; [("VAR(2)", [0.0]), ("no change", [0.0])]])
started = time()
Threads.@threads :greedy for o in reverse(collect(tune_start:T-1))

        for (m, grid) in methods, (k, value) in enumerate(grid)
                e = pair_weights(m, value, o)
                for L in lengths; o + L <= T && (losses[(L, m)][o, k] = loss(mean_path(e, 1, o, L), o, L)); end
        end
        for L in lengths
                o + L > T && continue
                losses[(L, "VAR(2)")][o, 1] = loss(mean_path(fill(1/(o - 1), o - 1), 2, o, L), o, L)
                losses[(L, "no change")][o, 1] = loss([X[o] for _ in 1:L], o, L)
        end
end
@printf("in %.0f s\n", time() - started)
serialize("temp/dairy/out-var-monthly-error-$(join(lengths, "-"))$(score == "end" ? "-end" : "")$(haskey(ENV, "LAST") ? "-to-" * ENV["LAST"] : "")$(prices == "dollars" ? "-dollars" : "")$(frequency == "monthly" ? "" : "-fortnightly")$(scenario_mean ? "-scenario-mean" : "")$(innovation_mean ? "-innovation-mean" : "")$(haskey(ENV, "WPF22_RANGE") ? "-wpf22-" * replace(ENV["WPF22_RANGE"], "," => "-") : "")$(window > 0 ? "-window-$window" : "")$(norm_order == 1 ? "-L1" : "").jls", (; dates, methods, lengths, losses))

function tuned(A, L, tests)

        map(tests) do o
                past = [t for t in tune_start:T-L if t + L <= o && (window == 0 || t > o - L - window)]
                totals = vec(sum(A[past, :], dims = 1))
                tied = findall(<=(minimum(totals)*(1 + 1e-12)), totals)
                A[o, tied[(length(tied) + 1) ÷ 2]]
        end
end
function versus(V, U, tests)

        z = [season[o+1] for o in tests]; d = [mean(V[z .== y]) - mean(U[z .== y]) for y in unique(z)]

        return @sprintf("%+.1f%% t %+.1f %d/%d", 100*(mean(V)/mean(U) - 1), mean(d)/(std(d)/sqrt(length(d))), count(<(0), d), length(d))
end
labels = Dict("SAA" => "VAR(1)", "Windowing" => "VAR(1) windowing", "Smoothing" => "VAR(1) smoothing", "WPF11" => "VAR(1) WPF11", "WPF22" => "VAR(1) WPF22",
              "VAR(2)" => "VAR(2)", "no change" => "no change")
root = get(ENV, "ROOT", "no") == "yes"                                 # yes: report root mean squared error ratios (tuning unchanged)
rel(x) = root ? sqrt(x) : x
S = Dict(); tests = Dict(L => [o for o in tune_start:T-L if o >= test_start] for L in lengths)
for L in lengths, m in names
        S[(L, m)] = m in ("VAR(2)", "no change") ? losses[(L, m)][tests[L], 1] : tuned(losses[(L, m)], L, tests[L])
end
@printf("\n%s GDT, squared L2 norm of the error in the mean %s %s; plain VAR(1) = 100%s, * best\n%-18s", frequency, prices == "dollars" ? "prices (\$/t, fitted on logs)" : "log prices", score == "end" ? "at step L only" : "path over steps 1 to L", root ? " (root mean squared error)" : "", frequency == "monthly" ? "months ahead" : "auctions ahead")
for L in lengths; @printf("  %6d", L); end; println()
for m in names
        @printf("%-18s", labels[m])
        for L in lengths; x = 100*rel(mean(S[(L, m)])/mean(S[(L, "SAA")])); best = 100*rel(minimum(mean(S[(L, q)]) for q in names)/mean(S[(L, "SAA")])); @printf("  %5.1f%s", x, x <= best + 1e-9 ? "*" : " "); end
        println()
end
println()
for m in ("WPF11", "WPF22"), r in ("SAA", "Smoothing", "no change")
        @printf("%-14s vs %-18s", labels[m], labels[r]); for L in lengths; @printf("  %-20s", versus(S[(L, m)], S[(L, r)], tests[L])); end; println()
end
@printf("\nforecasts: %s\n", join(["$L steps $(length(tests[L]))" for L in lengths], ", "))
