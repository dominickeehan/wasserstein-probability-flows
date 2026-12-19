# Woolworths in plain dollars. The same 90 random products split into blocks of 1, 3, 10, 30 or 90 products (and all 887
# products split by category). Each block has its own weights, every block uses the same λ in dollars, and total
# profit is summed over all blocks, so every block size is scored on exactly the same products and sales. Smoothing and
# windowing give the same weights whatever the blocks.
using Distributed, Serialization, Printf, Statistics, Random
addprocs(8)
@everywhere include("wpf-helpers.jl")
@everywhere include("counted-WPF.jl")
text = read("source/pricing/joint-night.jl", String); include_string(Main, text[findfirst("@everywhere begin", text)[1]:(findfirst("# Overnight run", text)[1] - 1)])
@everywhere begin
        # Profits of one block in week t for every WPF parameter, with the weeks of equal prices merged for WPF11.
        function block_profits(X, λ1, λ2, typical, t)

                T = t - 1; n = size(X, 2); Y = X[1:T, :]
                starts = [i for i in 1:T if i == 1 || Y[i, :] != Y[i - 1, :]]; counts = diff([starts; T + 1])
                D = [sum(abs, Y[i, :] .- Y[j, :]) for i in starts, j in starts]; C = [i == j ? 0.0 : sum(abs2, Y[i, :] .- Y[j, :]) / abs(j - i) for i in 1:T, j in 1:T]
                spread(e) = (w = zeros(T); for (k, i) in enumerate(starts); w[i] = e[k]; end; w)
                lists = vcat([length(starts) == 1 ? fill(1 / T, T) : spread(run_weights(D, λ, Float64.(counts))) for λ in λ1], [length(starts) == 1 ? fill(1 / T, T) : run_weights(C, λ, ones(T)) for λ in λ2])
                profits = zeros(length(lists), 3)
                for i in 1:n; order = sortperm(Y[:, i]); for (s, γ) in enumerate(costs), (k, w) in enumerate(lists); c = γ * typical[i]; x = best_price(Y[:, i], order, w, c); x <= X[t, i] + 1e-9 && (profits[k, s] += x - c); end; end

                return profits
        end
end
list = [parse.(Float64, split(split(line, '\t')[2])) for line in eachline("data/pricing-prices/woolworths.tsv")]; group = readlines("data/pricing-prices/woolworths-groups.txt")
W = minimum(length, list); X = reduce(hcat, [p[(end - W + 1):end] for p in list]); first_week = ceil(Int, 0.25W) + 1; typical = vec(median(X[1:(first_week - 1), :], dims = 1))
chosen = shuffle(MersenneTwister(2026), 1:size(X, 2))[1:90]; windows = collect(2:W-1); started = time()
# 30 random Woolworths products not among the 90 above, WPF11 only, plain dollars. Each product has its own WPF problem and tunes
# its own parameter. λ from 0.01 to 100 with 10 values plus last week's price and equal weights. 10 windows and 10 smoothing shares.
last_best(v) = findlast(>=(maximum(v) - 1e-9), v)
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
thirty = shuffle(MersenneTwister(30), setdiff(1:size(X, 2), chosen))[1:30]; λ1 = 10 .^ range(-1, 2, 31); weeks = first_week:W; H = length(weeks)
few = unique(round.(Int, exp.(range(log(2), log(0.95W), 30)))); tens = unique(round.(Int, range(1, length(shares), 24)))
R = pmap(((i, t),) -> block_profits(X[:, [i]], λ1, Float64[], typical[[i]], t), [(i, t) for i in thirty for t in weeks]; batch_size = 8)
base = pmap(((i, t),) -> week_profits(X[:, [i]], zeros(W, W), zeros(W, W), Float64[], Float64[], typical[[i]], few, t), [(i, t) for i in thirty for t in weeks]; batch_size = 8)
test = (ceil(Int, 0.5 * W) + 2 - first_week):H; at(a, d) = (a - 1) * H + d
println(length(test), " test weeks, ", sum(fetch(@spawnat w failed_runs[]) for w in workers()), " failed solves, ", round(Int, time() - started), " s")
for s in 1:3
        B = [base[at(a, d)][1][k, s] for a in 1:30, d in 1:H, k in 1:(2 + length(few) + length(shares))]; Q = [R[at(a, d)][k, s] for a in 1:30, d in 1:H, k in 1:31]; best = [base[at(a, d)][2][s] for a in 1:30, d in 1:H]
        lists = [("window", B[:, :, [1; 2 .+ eachindex(few); 2]]), ("smooth", B[:, :, [1; 2 + length(few) .+ tens; 2]]), ("WPF11", cat(B[:, :, 1:1], Q, B[:, :, 2:2]; dims = 3))]
        own(A) = [A[a, d, last_best(vec(sum(A[a, 1:(d - 1), :], dims = 1)))] for a in 1:30, d in test]; shared(A) = [A[a, d, last_best(vec(sum(A[:, 1:(d - 1), :], dims = (1, 2))))] for a in 1:30, d in test]
        score(x) = 100 * (sum(best[:, test]) - sum(x)) / (sum(best[:, test]) - sum(B[:, test, 2])); hind(A) = 100 * (sum(best[:, test]) - sum(maximum(sum(A[a, test, :], dims = 1)) for a in 1:30)) / (sum(best[:, test]) - sum(B[:, test, 2]))
        for (label, f) in (("own", own), ("shared", shared)); M = [f(A) for (_, A) in lists]; t(o) = (d = M[o] .- M[3]; p = vec(sum(d, dims = 2)); (newey_west(vec(sum(d, dims = 1))), mean(p) / (std(p) / sqrt(30)), count(<(-1e-9), p), count(>(1e-9), p)))
                @printf("cost %.1f, %-6s tuning: last week %.1f | window %.1f smooth %.1f WPF11 %.1f | WPF11 against smooth: t weeks %.1f, t products %.1f, better %d worse %d | against window: %.1f, %.1f, %d, %d\n", costs[s], label, score(B[:, test, 1]), score.(M)..., t(2)..., t(1)...); end
        @printf("cost %.1f, best own parameter in hindsight: window %.1f smooth %.1f WPF11 %.1f\n", costs[s], [hind(A) for (_, A) in lists]...)
        k = [argmax(vec(sum(lists[3][2][a, test, :], dims = 1))) for a in 1:30]; println("  products by best λ in hindsight (last week, ", join([@sprintf("%.2g", l) for l in λ1], ", "), ", equal): ", [count(==(j), k) for j in 1:33])
end
