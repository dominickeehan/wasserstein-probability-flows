# Scores of similar weeks and WPF11 on the 10 products of lambda-diagnosis.jl, and how the chance of a low price next week depends on the current price. Low is below the most common price so far.
using Serialization, Printf, Statistics
head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); q = [1, 2, 4, 8, 14, 16, 18, 21, 22, 26]
r = deserialize("temp/bidding/out/price-grids/woolworths.jls"); o = deserialize("temp/bidding/out/refine/woolworths.jls"); J = r.test
for s in 1:3; B = [x[q, :, :] for x in r.profits[s]]; best = r.best[s][q, J]; equal = Float64.(B[1][:, J, end]); score(x) = 100 * sum(best .- x) / sum(best .- equal); c, z = tune(B[3], J), tune(o["similar"][q, :, :, s], J); d = z .- c; @printf("cost %.1f WPF11 %.1f similar weeks %.1f t of WPF11 against it %.1f %.1f\n", r.costs[s], score(c), score(z), newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); end
usual(p) = (u = unique(p); u[argmax([count(==(x), p) for x in u])]); after = Dict(k => Bool[] for k in 0:4)
for a in q, t in (r.first_week):(r.W - 1); p = r.prices[:, a]; m = usual(p[1:t]); low = p .< m - 1e-9; k = 0; while k < 4 && low[t - k]; k += 1; end; push!(after[k], low[t + 1]); end
println("chance of a low price next week: ", join(["after $(k == 4 ? "4 or more" : k) low weeks in a row $(round(Int, 100 * mean(after[k])))% (n $(length(after[k])))" for k in 0:4], ", "))
