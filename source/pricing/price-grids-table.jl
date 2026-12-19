using Serialization, Printf, Statistics
# Scores of middle.jl with every method taking the middle of its tied parameters, then WPF11's gain by the number of modes of each
# product's prices. Modes are the peaks (at least 5% of the highest) of a Gaussian kernel density with Silverman's bandwidth, as in
# modality-kde.jl, on the prices in plain currency of the weeks before the test. Levels are distinct prices in the same weeks.
function newey_west(d, lags = 4); e = d .- mean(d); m = length(d); v = sum(abs2, e) / m + 2 * sum((1 - l / (lags + 1)) * sum(e[(l + 1):m] .* e[1:(m - l)]) / m for l in 1:lags); return v <= 1e-18 ? 0.0 : mean(d) / sqrt(v / m); end
t_products(p) = length(p) < 3 || std(p) < 1e-12 ? 0.0 : mean(p) / (std(p) / sqrt(length(p)))
ranks(v) = (o = sortperm(v); q = zeros(length(v)); i = 1; while i <= length(v); j = i; while j < length(v) && v[o[j + 1]] == v[o[i]]; j += 1; end; q[o[i:j]] .= (i + j) / 2; i = j + 1; end; q)
function modes(x)
        σ = std(x); if σ < 1e-9; return 1; end
        iqr = quantile(x, 0.75) - quantile(x, 0.25); h = 0.9 * (iqr > 1e-9 ? min(σ, iqr / 1.34) : σ) * length(x)^(-1 / 5); grid = range(minimum(x) - 3h, maximum(x) + 3h, length = 1024); f = [sum(exp(-0.5 * ((g - v) / h)^2) for v in x) for g in grid]
        return count(i -> f[i] > f[i - 1] && f[i] >= f[i + 1] && f[i] >= 0.05 * maximum(f), 2:1023)
end
middle(v) = (g = findall(>=(maximum(v) - 1e-5), v); g[div(end + 1, 2)])
function tune(A, test); past = cumsum(Float64.(A), dims = 2); return [Float64(A[a, d, middle(view(past, a, d - 1, :))]) for a in axes(A, 1), d in test]; end
# Windowing, smoothing and WPF11 with the proposed grids for the paper, at every supermarket finished by price-grids.jl.
chains = [c for c in ("woolworths", "coles", "billa", "spar", "hofer", "sparSi", "aeon", "watsons", "jasons", "parknshop", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria") if isfile("temp/bidding/out/price-grids/$c.jls")]
for s in 1:3
        counts = zeros(Int, 2, 3); gaps = zeros(0, 2); println("cost ", [0.3, 0.5, 0.7][s], ": products, test weeks | window smooth WPF11 | t against smooth, against window")
        for c in chains
                r = deserialize("temp/bidding/out/price-grids/$c.jls"); best = r.best[s][:, r.test]; equal = Float64.(r.profits[s][1][:, r.test, end]); M = [tune(A, r.test) for A in r.profits[s]]; score(x) = 100 * sum(best .- x) / sum(best .- equal)
                t(o) = (d = M[o] .- M[3]; (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2))))); v = (t(2), t(1)); global_gap = [score(M[3]) - score(M[2]) score(M[3]) - score(M[1])]; gaps = [gaps; global_gap]; for k in 1:2; counts[k, maximum(v[k]) <= -2 ? 1 : minimum(v[k]) >= 2 ? 3 : 2] += 1; end
                @printf("%-12s %3d %3d | %5.1f %5.1f %5.1f | %5.1f %5.1f | %5.1f %5.1f  %s\n", c, size(best)..., score.(M)..., v[1]..., v[2]..., maximum(v[1]) <= -2 ? "ahead" : minimum(v[1]) >= 2 ? "behind" : "level")
        end
        println("mean gap of WPF11 to smoothing and windowing ", round.(mean(gaps, dims = 1), digits = 2), ", lower score at ", sum(gaps .< 0, dims = 1), " of ", size(gaps, 1)); println("against smoothing ahead / level / behind ", counts[1, :], ", against windowing ", counts[2, :])
end
