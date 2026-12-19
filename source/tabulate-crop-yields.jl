using CSV, Statistics, Printf

# Tabulates the results of train-and-test-crop-yields.jl. For each penalty, prints the regret of every
# method on each crop's yields and rescaled yields, as the mean over its series with SAA on the
# yields = 100, then counts the series on which WPF11 on the yields is below smoothing and gives t
# statistics over years of its differences from smoothing and windowing.



results = CSV.File("data/train-and-test-crop-yields.csv")
by_year = CSV.File("data/train-and-test-crop-yields-by-year.csv")
methods = ["SAA", "Windowing", "Smoothing", "WPF11", "WPF22"]
regret = Dict((row.country, row.crop, row.region, row.rescaled, row.penalty, row.method) => row.regret for row in results)
relative_regret = Dict((row.country, row.crop, row.year, row.rescaled, row.penalty, row.method) => (row.relative_regret, row.series) for row in by_year)

# Crops of each country, with all its series together after them.
groups = [[(country, crop) for (country, crop) in unique(zip(results.country, results.crop))]; [(country, "all") for country in unique(results.country)]]
regions(country, crop) = unique((row.crop, row.region) for row in results if row.country == country && (crop == "all" || row.crop == crop))

# Newey-West standard error of the mean of x, as in train-and-test-crop-yields.jl.
function HAC_standard_error(x)

        n, lags = length(x), floor(Int, 4 * (length(x) / 100)^(2 / 9))
        variance = sum(abs2, x .- mean(x)) / n
        for lag in 1:lags; variance += 2 * (1 - lag / (lags + 1)) * sum((x[t] - mean(x)) * (x[t - lag] - mean(x)) for t in (lag + 1):n) / n; end

        return sqrt(variance / n)
end

# t statistic over years of the difference between two methods on the yields, where each year's
# difference is the mean over the series of the group scored that year.
function t_over_years(country, crop, penalty, method, comparator)

        crops = crop == "all" ? unique(row.crop for row in by_year if row.country == country) : [crop]
        years = sort(unique(row.year for row in by_year if row.country == country && row.crop in crops))
        difference = Float64[]
        for year in years
                keys = [(country, c, year, false, penalty) for c in crops if haskey(relative_regret, (country, c, year, false, penalty, method))]
                total = sum(relative_regret[(key..., method)][2] for key in keys)
                push!(difference, sum((relative_regret[(key..., method)][1] - relative_regret[(key..., comparator)][1]) * relative_regret[(key..., method)][2] for key in keys) / total)
        end

        return mean(difference) / HAC_standard_error(difference)
end

for penalty in unique(results.penalty)

        @printf("\npenalty %.2f, mean over series of the regret with SAA on the yields = 100\n%-22s | %-39s | %-39s | %-13s | %s\n%-22s |", penalty, "", "yields", "rescaled yields",
                "WPF11 below", "t over years of WPF11 against", "crop (series)")
        for _ in 1:2; for method in methods; @printf(" %7s", method == "Windowing" ? "Window" : method == "Smoothing" ? "Smooth" : method); end; print(" |"); end
        @printf(" %-13s | %9s %9s\n", "smoothing", "smoothing", "windowing")
        for (country, crop) in groups
                chosen = regions(country, crop)
                scores = [100 * regret[(country, c, region, rescaled, penalty, method)] / regret[(country, c, region, false, penalty, "SAA")] for (c, region) in chosen, method in methods, rescaled in (false, true)]
                @printf("%-22s |", "$country $crop ($(length(chosen)))")
                for rescaled_index in 1:2; for method_index in eachindex(methods); @printf(" %7.1f", mean(scores[:, method_index, rescaled_index])); end; print(" |"); end
                @printf(" %4d of %-5d | %+9.1f %+9.1f\n", count(scores[:, 4, 1] .< scores[:, 3, 1]), length(chosen), t_over_years(country, crop, penalty, "WPF11", "Smoothing"), t_over_years(country, crop, penalty, "WPF11", "Windowing"))
        end

end
