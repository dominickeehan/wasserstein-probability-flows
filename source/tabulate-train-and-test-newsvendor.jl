using CSV, Printf

# Tabulates the data from the train-and-test-newsvendor.jl script for each number of dimensions and
# modes at a shift size of 15.

plot_data = collect(CSV.File("data/train-and-test-newsvendor.tsv", delim = '\t'))

dimension_counts = 1:4
mode_counts = 1:4
shift_size = 15
methods = [method for method in ["SAA", "Last demand", "Windowing", "Smoothing", "DLBA", "Kalman filter", "WPF11", "WPF22"] if any(row.method == method for row in plot_data)]
data_row(method, dimensions, modes) = only(row for row in plot_data if row.method == method && row.dimensions == dimensions && row.modes == modes && row.shift_size == shift_size)



# Print a table with a row for each number of dimensions and method and a column for each number of modes.
function print_table(title, entry)

        println("\n$title\n", rpad("dimensions, method", 24), join([lpad("$modes mode" * (modes == 1 ? "" : "s"), 15) for modes in mode_counts]))
        for dimensions in dimension_counts, method in methods
                println(rpad("$dimensions  $method", 24), join([lpad(entry(data_row(method, dimensions, modes)), 15) for modes in mode_counts]))

        end

        return nothing
end

print_table("Average cost of the oracle in % of that of each method (higher is better)", row -> @sprintf("%.1f ± %.1f", row.performance, row.performance_standard_error))
print_table("Average cost against WPF11 in % (above 0 costs more than WPF11)", row -> @sprintf("%+.1f ± %.1f", row.difference, row.difference_standard_error))



# Rows of the latex table. Bold marks the best method of each setting.
println("\nLatex rows")
best(dimensions, modes) = maximum(data_row(method, dimensions, modes).performance for method in methods)
for dimensions in dimension_counts

        for method in methods
                entries = [(row = data_row(method, dimensions, modes); value = @sprintf("%.1f", row.performance); row.performance == best(dimensions, modes) ? "\\mathbf{$value}" : value) * @sprintf(" \\pm %.1f", data_row(method, dimensions, modes).performance_standard_error) for modes in mode_counts]
                println(method == methods[1] ? "\$$dimensions\$" : "", " & $method & ", join(["\$$entry\$" for entry in entries], " & "), " \\\\")

        end
        println("\\addlinespace")

end
