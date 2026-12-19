# Parameters that each product and cost prefers over the tuning weeks of the saved runs of equal-lists.jl, to judge the grid ranges. No test weeks.
using Serialization, Printf, Statistics
middle(v) = (g = findall(>=(maximum(v) - 1e-5), v); g[div(end + 1, 2)]); q(x) = isempty(x) ? "" : join([@sprintf("%.3g", z) for z in quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])], " ")
raw, scaled, α, prices = Float64[], Float64[], Float64[], Float64[]; ends = zeros(Int, 3); flat = 0; aends = zeros(Int, 2); lost = zeros(2, 3); gain = 0.0; shares = 10 .^ range(-3, 0, 31)[1:30]
for f in readdir("temp/bidding/out/equal-lists")
        r = deserialize("temp/bidding/out/equal-lists/$f"); λ = r.λ1; before = 1:(first(r.test) - 1); append!(prices, r.typical); mine = Float64[]; mine2 = Float64[]
        for s in 1:3, a in axes(r.prices, 2)
                v = vec(sum(Float64.(r.profits[s][3][a, before, :]), dims = 1)); u = vec(sum(Float64.(r.profits[s][2][a, before, :]), dims = 1)); p = r.typical[a]
                if maximum(v) - minimum(v) < 1e-5; global flat += 1; continue; end
                i = middle(v); if i == 1; ends[1] += 1; elseif i == length(v); ends[2] += 1; else; ends[3] += 1; push!(raw, λ[i - 1]); push!(scaled, λ[i - 1] * p); push!(mine, λ[i - 1]); push!(mine2, λ[i - 1] * p); end
                # Profit given up over the tuning weeks when λ p is kept within a range (end points always allowed).
                global gain += (maximum(v) - v[end]) / p
                for (k, (lo, hi)) in enumerate(((1, 1e3), (0.1, 1e3), (1, 1e2))); keep = [j == 1 || j == length(v) || lo <= λ[j - 1] * p <= hi for j in eachindex(v)]; lost[1, k] += (maximum(v) - maximum(v[keep])) / p; end
                order = [1; 31:-1:2; 32]; j = order[middle(u[order])]; j == 1 ? (aends[1] += 1) : j == 32 ? (aends[2] += 1) : push!(α, shares[j - 1])
        end
        @printf("%-12s weeks %d, median price %.2f (5%% %.2f, 95%% %.2f) | best λ %s | λ times price %s\n", f[1:(end - 4)], r.W, median(r.typical), quantile(r.typical, 0.05), quantile(r.typical, 0.95), q(mine), q(mine2))
end
println("all: no difference between parameters ", flat, ", last week only ", ends[1], ", equal weights ", ends[2], ", inside ", ends[3])
println("best λ, 5 25 50 75 95%: ", q(raw), " | times price ", q(scaled), " | spread 95%/5%: ", round(quantile(raw, 0.95) / quantile(raw, 0.05)), " against ", round(quantile(scaled, 0.95) / quantile(scaled, 0.05)))
println("share of WPF11's gain over equal weights given up with λ times price in 1 to 1000, 0.1 to 1000, 1 to 100: ", round.(100 .* lost[1, :] ./ gain, digits = 2), "%")
println("smoothing: last week only ", aends[1], ", equal ", aends[2], ", inside ", length(α), ", best α ", q(α), ", share below 0.002 ", round(100 * mean(α .< 0.002), digits = 1), "%")
E(T, a) = (w = (1 - a) .^ (0:(T - 1)); sum(w)^2 / sum(abs2, w) / T); L(T, a) = (w = max.(0, 1 .- a .* (1:T)); sum(w)^2 / sum(abs2, w) / T)
for T in (100, 161, 498); println("T ", T, " effective sample size as a share of T, smoothing at 1e-4, 1e-3, 1e-2: ", round.(E.(T, (1e-4, 1e-3, 1e-2)), digits = 4), ", DLBA weights: ", round.(L.(T, (1e-4, 1e-3, 1e-2)), digits = 4)); end
