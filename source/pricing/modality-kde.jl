using Serialization, Printf, Statistics

# WPF11's gain over smoothing by the number of modes of each series, across data sets. The modes
# are the local maxima (at least 5% of the highest) of a Gaussian kernel density of the logs of
# the first 104 values (log(1 + value) for demands), with Silverman's rule-of-thumb bandwidth
# 0.9 min(σ, IQR / 1.34) n^(-1/5) (σ alone when the IQR is zero). Prints per data set and number
# of modes the t statistic across series of the loss of WPF11 less that of smoothing (negative
# favours WPF11) and the number of series. Reads the dumps of pooled-general.jl and
# report-newsvendor.jl. julia modality-kde.jl LABEL=DUMP=KEY=prices|demands ...
function modes(values, kind)
        x = kind == "prices" ? log.(values[1:min(104, end)]) : log1p.(values[1:min(104, end)])
        σ = std(x)
        if σ < 1e-9; return 1; end
        iqr = quantile(x, 0.75) - quantile(x, 0.25)
        h = 0.9 * (iqr > 1e-9 ? min(σ, iqr / 1.34) : σ) * length(x)^(-1 / 5)
        grid = range(minimum(x) - 3h, maximum(x) + 3h, length = 512)
        f = [sum(exp(-0.5 * ((g - v) / h)^2) for v in x) for g in grid]
        return count(i -> f[i] > f[i - 1] && f[i] >= f[i + 1] && f[i] >= 0.05 * maximum(f), 2:511)
end

edges = [0, 1, 2, 3, 4, 6, 1000]
name(b) = edges[b + 1] > 100 ? "$(edges[b] + 1) or more" : edges[b] + 1 == edges[b + 1] ? "$(edges[b + 1])" : "$(edges[b] + 1) to $(edges[b + 1])"
@printf("%-22s %7s", "", "median"); for b in 1:(length(edges) - 1); @printf(" %15s", name(b)); end; println("   (t of WPF11 less smoothing, series)")
for arg in ARGS
        label, file, key, kind = split(arg, "=")
        rows = [(modes(x[2], kind), x[3]["WPF11"] - x[3]["smoothing"]) for x in deserialize(file)[parse(Float64, key)] if get(x[3], "SAA all", 1.0) > 1e-9]
        @printf("%-22s %7.1f", label, median(first.(rows)))
        for b in 1:(length(edges) - 1)
                d = [r[2] for r in rows if edges[b] < r[1] <= edges[b + 1]]
                length(d) < 8 ? @printf(" %15s", isempty(d) ? "" : "($(length(d)))") : @printf(" %6.1f (%5d)", mean(d) / (std(d) / sqrt(length(d))), length(d))
        end
        println()
end
