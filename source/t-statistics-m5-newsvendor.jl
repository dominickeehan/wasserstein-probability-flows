using Serialization, Statistics, Printf

# Tests the Wisconsin cases where WPF22 came out ahead of smoothing in ex-post-m5-newsvendor.jl.
# For each method's best fixed parameter in hindsight, prints the cost of WPF22 and WPF11 against
# smoothing and the t statistic of their differences over targets with a Newey-West standard error.
# Run as julia source/t-statistics-m5-newsvendor.jl.



# Mean of d over its Newey-West standard error with the usual automatic lag.
function HAC_t(d)

        m, lags = length(d), floor(Int, 4 * (length(d) / 100)^(2 / 9))
        v = sum(abs2, d .- mean(d)) / m
        for l in 1:lags; v += 2 * (1 - l / (lags + 1)) * sum((d[i] - mean(d)) * (d[i - l] - mean(d)) for i in l + 1:m) / m; end

        return mean(d) / sqrt(v / m)
end

for (file, name) in [("store-foods-weekday-N100-lead1-relative-step6", "WI_2"), ("store-foods-weekday-N100-lead1-relative-step6", "WI_3"),
                     ("state-foods-weekday-N100-lead1-relative-step6", "WI"), ("state-foods-weekday-N150-lead1-relative-step6", "WI"),
                     ("state-foods-weekday-N52-lead1-relative-step6", "WI"), ("store-foods-weekday-N150-lead1-relative-step6", "WI_2")]
        o = deserialize("temp/m5/out/$file.jls")
        r = only(r for r in o.results if r.name == name)
        for (s, τ) in enumerate(o.τs)
                L = r.losses[:, :, s]
                best(m) = (c = findall(==(m), o.method_names); c[argmin(vec(sum(L[:, c], dims = 1)))])
                WPF22, WPF11, smoothing = L[:, best("WPF22")], L[:, best("WPF11")], L[:, best("smoothing")]
                @printf("%-48s %-5s τ %.1f  WPF22 vs smoothing %+5.1f%% (t %+.1f)  WPF11 %+5.1f%% (t %+.1f)\n", file, name, τ,
                        100 * (sum(WPF22) / sum(smoothing) - 1), HAC_t(WPF22 - smoothing), 100 * (sum(WPF11) / sum(smoothing) - 1), HAC_t(WPF11 - smoothing))
        end

end
