using Serialization, Statistics, Printf
# The same features for every chain, medians over products: distinct prices in the first 117
# weeks, changes a year of the regular price (highest of the last 4 weeks), share of weeks on deal,
# share of weeks at the most common price of the last 52 weeks, spread (interquartile range of log price changes).
# julia chain-features.jl NAME=FILE[,FILE...] ...
for a in ARGS
        name, files = split(a, '=')
        S = [s for f in split(files, ',') for s in values(deserialize(String(f))) if length(s) > 110]
        levels = [length(unique(s[1:min(117, end)])) for s in S]
        regular = [[maximum(s[max(1, t - 3):t]) for t in eachindex(s)] for s in S]
        rc = [52 * count(!=(0), diff(r[4:end])) / length(r) for r in regular]
        deal = [mean(s .< r .- 1e-9) for (s, r) in zip(S, regular)]
        depth = [(b = s .< r .- 1e-9; any(b) ? median(1 .- s[b] ./ r[b]) : 0.0) for (s, r) in zip(S, regular)]
        spell = [(b = s .< r .- 1e-9; n = count(i -> b[i] && (i == 1 || !b[i - 1]), eachindex(b)); n == 0 ? 0.0 : count(b) / n) for (s, r) in zip(S, regular)]
        recur = [mean(any(abs(s[t + 13] - s[u]) < 1e-9 for u in max(1, t - 103):t) for t in 60:(length(s) - 13)) for s in S]
        drift = [(52 * abs(log(median(s[(end - 25):end]) / median(s[1:26])))) / (length(s) - 26) for s in S]
        @printf("%-13s %4d products | levels %4.1f | regular changes a year %.1f | on deal %3.0f%% | deal depth %3.0f%% | deal length %.1f weeks | price in 13 weeks seen before %3.0f%% | drift a year %.1f%%\n", name, length(S), median(levels), median(rc), 100 * median(deal), 100 * median(depth), median(spell), 100 * median(recur), 100 * median(drift))
end
