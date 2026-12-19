# WPF11 with a constant λ against last week's price, windowing, smoothing and similar weeks, on up to 100 products at each of 18 supermarkets. Products 1 to 30 come from price-grids.jl and the others from lambda-fresh.jl or constant-more.jl.
# Similar weeks weight each past week by exp(-|price before it - price now| / h), with h tuned like every other parameter. Positive t means WPF11 earns less than the other method.
using Serialization, Printf, Statistics
include("refine-functions.jl"); head = read("source/pricing/middle-score.jl", String); include_string(Main, head[1:(findfirst("chains = [", head)[1] - 1)]); names = ["previous", "window", "smooth", "similar", "WPF11"]
chains = [c for c in ["woolworths", "coles", "hofer", "sparSi", "billa", "spar", "konzum", "lidl", "kaufland", "metro", "loblaws", "nofrills", "voila", "walmart", "saveonfoods", "tandt", "galleria", "walmartus", "aeon", "watsons", "parknshop", "jasons", "wellcome", "econsave", "mydin"] if isfile("temp/bidding/out/price-grids/$c.jls") || isfile("temp/bidding/out/constant-more/$c.jls")]; bands = [0.0; collect(logrange(1e-3, 1, 30)); Inf]
function similar_profits(prices, typical, H)

        W, N = size(prices); first_week = W - H + 1; P = zeros(N, H, length(bands), 3)
        Threads.@threads :greedy for (i, d) in vec([(i, d) for i in 1:N, d in 1:H]); T = first_week + d - 2; p = prices[1:T, i]; y = prices[T + 1, i]; for (k, h) in enumerate(bands); w = h == Inf ? fill(1 / T, T) : similar_weights(p, h * typical[i]); for s in 1:3; c = [0.3, 0.5, 0.7][s] * typical[i]; z = best_price(p, w, c); P[i, d, k, s] = z <= y + 1e-9 ? z - c : 0.0; end; end; end

        return P
end
function load(c)

        if !isfile("temp/bidding/out/price-grids/$c.jls")
                o = deserialize("temp/bidding/out/constant-more/$c.jls"); H = size(o.best, 2); Q = similar_profits(o.prices, o.typical, H)
                return o.test, [o.best[:, :, s] for s in 1:3], [[Float64.(o.P[m][:, :, :, s]) for m in 1:3] for s in 1:3], [Q[:, :, :, s] for s in 1:3]
        end
        r = deserialize("temp/bidding/out/price-grids/$c.jls"); H = size(r.best[1], 2); best = [r.best[s] for s in 1:3]; B = [[Float64.(r.profits[s][m]) for m in 1:3] for s in 1:3]; prices, typical = r.prices, r.typical
        for f in ("temp/bidding/out/lambda-fresh/$c.jls", "temp/bidding/out/constant-more/$c.jls"); isfile(f) || continue; o = deserialize(f); o.test == r.test || error(c); for s in 1:3; best[s] = [best[s]; o.best[:, :, s]]; for m in 1:3; B[s][m] = cat(B[s][m], Float64.(o.P[m][:, :, :, s]); dims = 1); end; end; prices = [prices o.prices]; typical = [typical; o.typical]; end
        Q = similar_profits(prices, typical, H)

        return r.test, best, B, [Q[:, :, :, s] for s in 1:3]
end
data = [load(c) for c in chains]; println("products ", join(["$c $(size(q[2][1], 1))" for (c, q) in zip(chains, data)], ", "), ", total ", sum(size(q[2][1], 1) for q in data))
for s in 1:3
        S, new, h1, h2 = (zeros(0, 5) for _ in 1:4); tally = zeros(Int, 4, 3); counts = zeros(Int, 4, 2); println("\ncost ", [0.3, 0.5, 0.7][s], "  ", join(names, " "), " | t of WPF11 against each over weeks/products")
        for (c, (J, best, B, Q)) in zip(chains, data)
                b = best[s][:, J]; equal = B[s][1][:, J, end]; score(x, q = axes(b, 1), h = 1:length(J)) = 100 * sum(b[q, h] .- x[q, h]) / sum(b[q, h] .- equal[q, h]); M = [B[s][1][:, J, 1], tune(B[s][1], J), tune(B[s][2], J), tune(Q[s], J), tune(B[s][3], J)]; N = size(b, 1); half = length(J) ÷ 2
                S = [S; score.(M)']; N > 30 && (new = [new; [score(m, 31:N) for m in M]']); h1 = [h1; [score(m, 1:N, 1:half) for m in M]']; h2 = [h2; [score(m, 1:N, (half + 1):length(J)) for m in M]']; ts = []
                for k in 1:4; d = M[k] .- M[5]; d[abs.(d) .< 1e-4] .= 0; t = all(iszero, d) ? (0.0, 0.0) : (newey_west(vec(sum(d, dims = 1))), t_products(vec(sum(d, dims = 2)))); push!(ts, t); tally[k, maximum(t) <= -2 ? 1 : minimum(t) >= 2 ? 3 : 2] += 1; g = vec(sum(d, dims = 2)); counts[k, :] .+= [count(<(-1e-4), g), count(>(1e-4), g)]; end
                println(rpad(c, 12), join([@sprintf("%7.1f", x) for x in S[end, :]]), " | ", join([@sprintf("%s %.1f/%.1f", n, t...) for (n, t) in zip(names, ts)], "  "))
        end
        show(X) = join([@sprintf("%7.1f", x) for x in mean(X, dims = 1)]); println("mean        ", show(S), "\nnew products", show(new), " (", size(new, 1), " supermarkets)\nfirst half  ", show(h1), "\nsecond half ", show(h2))
        for k in 1:4; d = S[:, 5] .- S[:, k]; e = new[:, 5] .- new[:, k]; @printf("   WPF11 against %-8s ahead level behind %s, lower at %d higher at %d, gap %+.2f (t %.1f), new products %+.2f (t %.1f), products better %d worse %d\n", names[k], tally[k, :], count(d .< -0.05), count(d .> 0.05), mean(d), mean(d) / (std(d) / sqrt(length(d))), mean(e), mean(e) / (std(e) / sqrt(length(e))), counts[k, :]...); end
end
