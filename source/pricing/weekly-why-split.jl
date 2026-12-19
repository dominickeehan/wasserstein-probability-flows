using Serialization, Printf, Statistics

# Splits of WPF11 minus smoothing (% of best profit) by the features of weekly-why.jl, pooled over
# products, with and without Australia, and rank correlations over chains and within chains.
# Stickiness = chance a deal goes on next week + chance a full price goes on next week - 1, which is
# 0 when next week's side does not depend on this week's and 1 when it never changes.
rows = [merge(r, (; sticky = r.staylow + r.stayhigh - 1)) for r in deserialize("temp/bidding/out/weekly-why.jls")]
ranks(v) = (o = sortperm(v); q = zeros(length(v)); i = 1; while i <= length(v); j = i; while j < length(v) && v[o[j + 1]] == v[o[i]]; j += 1; end; q[o[i:j]] .= (i + j) / 2; i = j + 1; end; q)
spearman(a, b) = cor(ranks(a), ranks(b))
t(d) = mean(d) / (std(d) / sqrt(length(d)))
features = [:changes, :returns, :levels, :spread, :staylow, :stayhigh, :sticky, :low, :highs]
for cost in (0.3, 0.5, 0.7)
        R = [r for r in rows if r.cost == cost]; chains = unique(r.chain for r in R)
        @printf("\ncost %.1f, %d products\nrank correlation with WPF11 minus smoothing (positive = more of it is worse for WPF)\n%-10s %10s %22s %14s\n", cost, length(R), "", "19 chains", "17 without Australia", "within chains")
        for f in features
                m(c, g) = mean(filter(isfinite, [Float64(getfield(r, g)) for r in R if r.chain == c]))
                others = [c for c in chains if !(c in ("coles", "woolworths"))]
                inside = [spearman([getfield(r, f) for r in Q], [r.difference for r in Q]) for c in chains for Q in [[r for r in R if r.chain == c && isfinite(getfield(r, f))]] if length(Q) > 20 && std([getfield(r, f) for r in Q]) > 0 && std([r.difference for r in Q]) > 0]
                @printf("%-10s %10.2f %22.2f %8.2f (%d of %d positive)\n", f, spearman([m(c, f) for c in chains], [m(c, :difference) for c in chains]), spearman([m(c, f) for c in others], [m(c, :difference) for c in others]), mean(inside), count(>(0), inside), length(inside))
        end
        for (label, Q) in (("all chains", R), ("without Australia", [r for r in R if !(r.chain in ("coles", "woolworths"))]))
                println("  ", label, ": stickiness (rows) by changes of the 8-week high a year (columns under 1, 1 to 2, over 2), mean difference (t, products)")
                for (a, b) in ((-1.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01))
                        @printf("  %4.1f to %4.1f |", a, b)
                        for (x, y) in ((0, 1), (1, 2), (2, 99)); d = [r.difference for r in Q if isfinite(r.sticky) && a <= r.sticky < b && x <= r.highs < y]; length(d) < 8 ? @printf(" %20s |", "too few") : @printf(" %6.2f (%5.1f, %4d) |", mean(d), t(d), length(d)); end
                        d = [r.difference for r in Q if isfinite(r.sticky) && a <= r.sticky < b]; length(d) < 8 ? println(" too few") : @printf(" all %6.2f (%5.1f, %4d), smoothing %.1f, WPF11 %.1f\n", mean(d), t(d), length(d), mean(r.smoothing for r in Q if isfinite(r.sticky) && a <= r.sticky < b), mean(r.WPF11 for r in Q if isfinite(r.sticky) && a <= r.sticky < b))
                end
        end
end
