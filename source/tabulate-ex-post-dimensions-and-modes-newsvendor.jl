include("ex-post-multi-modal-and-multi-dimensional-newsvendor-setup.jl")

# Ex-post costs of DLBA and WPF with the L1 norm against smoothing for 1 to 10 dimensions and modes,
# with the mode shifts of the Table 2 and Table 3 scripts. Extends the Table 3 script, whose
# results it repeats for up to 4 dimensions and modes. Saves the results to
# data/ex-post-dimensions-and-modes-newsvendor.csv and prints the rows of a latex table for each method.



Dimensions = 1:10
Modes = 1:10
shift_size = 15.0  # Standard deviation of the mode shifts.

methods = [("Smoothing", smoothing_order, smoothing_parameters),
           ("DLBA", DLBA_order, DLBA_parameters),
           ("WPF", WPF_order, WPF_parameters)]



# Loop through every number of dimensions and modes and save a row for each method with its
# percentage difference from smoothing, paired by repetition as in the Table 3 script, after each setting.
results = []
for dimensions in Dimensions, modes in Modes

        demands, future_demands = simulate(dimensions, modes, shift_size)
        costs = Dict(method => ex_post(solve_for_order, parameters, demands, future_demands) for (method, solve_for_order, parameters) in methods)

        smoothing = costs["Smoothing"][1]
        line = @sprintf("%2d dimensions %2d modes | smoothing %.2f", dimensions, modes, mean(smoothing))
        for (method, _, _) in methods
                method_costs, parameter = costs[method]
                difference = mean(method_costs - smoothing) / mean(smoothing) * 100
                difference_sem = sem(method_costs - smoothing) / mean(smoothing) * 100
                push!(results, (dimensions = dimensions, modes = modes, method = method, cost = mean(method_costs), cost_sem = sem(method_costs), parameter = string(parameter),
                                difference = difference, difference_sem = difference_sem))
                if method != "Smoothing"; line *= @sprintf(" | %s %+.1f ± %.1f%% at %s", method, difference, difference_sem, parameter); end

        end
        println(line)
        CSV.write("data/ex-post-dimensions-and-modes-newsvendor.csv", results)

end



# Rows of a latex table of each method's percentage differences from smoothing, as the Table 3
# script prints them.
digits = 1
for method in ["DLBA", "WPF"]

        println(method)
        for dimensions in Dimensions
                print("    \$$dimensions\$")

                for modes in Modes
                        row = results[findfirst(row -> row.dimensions == dimensions && row.modes == modes && row.method == method, results)]
                        percentage_average_difference = round(row.difference, digits = digits)
                        kern = ifelse(sign(percentage_average_difference) == 1, "\\textcolor{white}{+}", "")
                        percentage_sem_difference = round(row.difference_sem, digits = digits)
                        print(" & \$"*kern*"$percentage_average_difference \\pm $percentage_sem_difference\$")

                end
                println(" \\\\")

        end
end
