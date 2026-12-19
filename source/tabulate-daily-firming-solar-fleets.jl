using CSV, Statistics, Printf

# Tabulates the results of train-and-test-daily-firming-solar-fleets.jl. For each penalty, prints the
# regret of every method on each fleet's output and on its rescaled output, with SAA on the output
# = 100, and counts the fleets on which each WPF variant on the output is below the comparators.



results = CSV.File("data/train-and-test-daily-firming-solar-fleets.csv")
fleets = unique(results.fleet)
methods = ["SAA", "Windowing", "Smoothing", "WPF11", "WPF22"]
regret = Dict((row.fleet, row.rescaled, row.penalty, row.method) => row.regret for row in results)

for penalty in unique(results.penalty)

        # Regrets (fleets × methods × 2) on the output and on the rescaled output with SAA on the output = 100.
        scores = [100 * regret[(fleet, rescaled, penalty, method)] / regret[(fleet, false, penalty, "SAA")] for fleet in fleets, method in methods, rescaled in (false, true)]

        @printf("\npenalty %.2f, regret with SAA on the output = 100\n%-20s | %-39s | %-39s\n%-20s |", penalty, "", "output", "rescaled output", "fleet")
        for _ in 1:2; for method in methods; @printf(" %7s", method == "Windowing" ? "Window" : method == "Smoothing" ? "Smooth" : method); end; print(" |"); end
        println()
        for (fleet_index, fleet) in enumerate(fleets)
                @printf("%-20s |", fleet)
                for rescaled_index in 1:2; for method_index in eachindex(methods); @printf(" %7.1f", scores[fleet_index, method_index, rescaled_index]); end; print(" |"); end
                println()
        end
        @printf("%-20s |", "mean")
        for rescaled_index in 1:2; for method_index in eachindex(methods); @printf(" %7.1f", mean(scores[:, method_index, rescaled_index])); end; print(" |"); end
        println()

        # Fleets on which a WPF variant on the output is below each comparator.
        for (variant, variant_index) in (("WPF11", 4), ("WPF22", 5))
                WPF = scores[:, variant_index, 1]
                best_rescaled = minimum(scores[:, :, 2], dims = 2)
                @printf("%s on the output is below smoothing on the output in %d of %d fleets, below SAA on the rescaled output in %d, below smoothing on the rescaled output in %d and below every method on the rescaled output in %d\n",
                        variant, count(WPF .< scores[:, 3, 1]), length(fleets), count(WPF .< scores[:, 1, 2]), count(WPF .< scores[:, 3, 2]), count(WPF .< best_rescaled))
        end
end
