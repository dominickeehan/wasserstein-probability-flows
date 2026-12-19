# Woolworths in plain dollars. The same 90 random products split into blocks of 1, 3, 10, 30 or 90 products (and all 887
# products split by category). Each block has its own weights, every block uses the same λ in dollars, and total
# profit is summed over all blocks, so every block size is scored on exactly the same products and sales. Smoothing and
# windowing give the same weights whatever the blocks.
using Distributed, Serialization, Printf, Statistics, Random
addprocs(12)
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
# Fresh check on the 797 Woolworths products not among the 90 above. One λ in dollars for the whole supermarket, own weights for
# each product, λ from 0.01 to 100 with 10 values plus last week's price and equal weights.
others = setdiff(1:size(X, 2), chosen); λ1 = λ2 = 10 .^ range(-2, 2, 10); weeks = first_week:W; total = [zeros(22 - 2, 3) for _ in weeks]; kept = Dict{Int, Any}()
for part in Iterators.partition(others, 100)
        tasks = [(i, t) for i in part for t in weeks]; R = pmap(((i, t),) -> block_profits(X[:, [i]], λ1, λ2, typical[[i]], t), tasks; batch_size = 8)
        for (a, i) in enumerate(part); kept[i] = R[((a - 1) * length(weeks) + 1):(a * length(weeks))]; end
        @printf("%d products done, %d failed solves, %.0f s\n", length(kept), sum(fetch(@spawnat w failed_runs[]) for w in workers()), time() - started); flush(stdout)
end
base = pmap(i -> [week_profits(X[:, [i]], zeros(W, W), zeros(W, W), Float64[], Float64[], typical[[i]], windows, t) for t in weeks], others)
serialize("temp/bidding/out/woolworths-others.jls", (; W, first_week, others, λ1 = collect(λ1), λ2 = collect(λ2), P = [kept[i] for i in others], windows, shares, base, typical = typical[others]))
println("done in ", round(Int, time() - started), " s")
