# Woolworths in plain dollars, all products in one problem. Checks the solver against the COPT program of source/weights.jl,
# the pricing against a direct search, and the loss over a very fine and very wide list of penalties.
using Distributed, Serialization, Printf, Statistics, Random
addprocs(10)
@everywhere include("wpf-helpers.jl")
@everywhere include("counted-WPF.jl")
text = read("source/pricing/joint-night.jl", String); block = text[findfirst("@everywhere begin", text)[1]:(findfirst("# Overnight run", text)[1] - 1)]; include_string(Main, block)
include("../weights.jl")
list = [parse.(Float64, split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/woolworths.tsv")]
W = minimum(length, list); X = reduce(hcat, [p[(end - W + 1):end] for p in list]); n = size(X, 2); first_week = ceil(Int, 0.25W) + 1; typical = vec(median(X[1:(first_week - 1), :], dims = 1))
D = [sum(abs, X[i, :] .- X[j, :]) for i in 1:W, j in 1:W]; S = [sum(abs2, X[i, :] .- X[j, :]) for i in 1:W, j in 1:W]; C = [i == j ? 0.0 : S[i, j] / abs(j - i) for i in 1:W, j in 1:W]
println("solver against COPT, largest difference in any weight")
for T in (50, 100, 160), (name, A, λs) in (("WPF11", D, (1, 6, 30) ./ 975), ("WPF22", C, (2, 30, 500) ./ 8033)), λ in λs; ours = run_weights(A[1:T, 1:T], λ, ones(T)); theirs = WPF_weights([X[t, :] for t in 1:T], λ, nothing; distances = A); @printf("%s T %d λ %.2g: %.1e, effective weeks %.1f, weight on the latest week %.2f\n", name, T, λ, maximum(abs, ours .- theirs), 1 / sum(abs2, ours), ours[T]); end
println("pricing against a direct search, largest difference in weighted profit: ", maximum(1:2000) do r; v = X[1:100, rand(1:n)]; w = rand(100) .^ 3; w ./= sum(w); c = rand() * median(v); p(x) = isinf(x) ? 0.0 : (x - c) * sum(w[v .>= x - 1e-9]); max(0.0, maximum(p, unique(v))) - p(best_price(v, sortperm(v), w, c)); end)
println("distances between weeks: nearest earlier week / median earlier week, median over weeks ", round(median(minimum(D[t, 1:(t - 1)]) / median(D[t, 1:(t - 1)]) for t in 60:W), digits = 2), " (L1), ", round(median(minimum(S[t, 1:(t - 1)]) / median(S[t, 1:(t - 1)]) for t in 60:W), digits = 2), " (squared)")
println("median L1 distance by weeks apart 1, 2, 3, 4, 6, 8, 13, 26, 52, 104: ", [round(Int, median(D[t, t - k] for t in (k + 1):W)) for k in (1, 2, 3, 4, 6, 8, 13, 26, 52, 104)])
λ1 = [10.0^(k / 24) / 975 for k in -48:96]; λ2 = [10.0^(k / 16) / 8033 for k in -32:96]; windows = collect(2:W-1)
results = pmap(t -> week_profits(X, D, C, λ1, λ2, typical, windows, t), first_week:W)
serialize("temp/bidding/out/woolworths-fine.jls", (; W, n, first_week, costs, windows, shares, λ1, λ2, m1 = 975.0, m2 = 8033.0, profits = first.(results), clairvoyant = last.(results)))
println("failed solves ", sum(fetch(@spawnat w failed_runs[]) for w in workers()))
