using Distributed, Serialization, Statistics, Printf, CSV

# Trains and tests SAA, the last demand, windowing, smoothing, DLBA, a Kalman filter and the WPFs on
# simulated newsvendor problems. Saves the average costs to data/train-and-test-newsvendor.tsv for
# the plot-train-and-test-newsvendor.jl and tabulate-train-and-test-newsvendor.jl scripts. Takes
# about [TIME] on 14 cores.
addprocs(14; exeflags = "--threads=1")
@everywhere include(joinpath($(@__DIR__), "train-and-test-newsvendor-setup.jl"))



# mode shifts. The figure has 3 dimensions with 1, 2 and 3 modes and the table has a shift size of 15.
# mode shifts. The figure has 3 dimensions with 1, 2 and 3 modes and the table has a shift size of
figure_settings = [(3, modes, shift_size) for shift_size in [0, 5, 10, 15, 20] for modes in 1:3]
table_settings = [(dimensions, modes, 15) for dimensions in 1:4 for modes in 1:4]
settings = unique([figure_settings; table_settings])

# Repetitions run in blocks, which are saved so that a stopped run can carry on.
repetition_blocks = [((block - 1) * 50 + 1):(block * 50) for block in 1:8]
results_folder = "temp/train-and-test-newsvendor-results"
mkpath(results_folder)



# Loop through every WPF and block of repetitions and save the results of every setting. WPF22 is
# only in the table.
for WPF in ["WPF11", "WPF22"], repetitions in repetition_blocks

        results_file = "$results_folder/$WPF-$(first(repetitions))-$(last(repetitions)).jls"
        if isfile(results_file); continue; end

        jobs = [(setting, repetition) for repetition in repetitions for setting in (WPF == "WPF11" ? settings : table_settings)]
        seconds = @elapsed results = pmap(((setting, repetition),) -> train_and_test(WPF, repetition, setting...), jobs)
        serialize(results_file, [(; setting, repetition, result...) for ((setting, repetition), job_results) in zip(jobs, results) for result in job_results])
        @printf("%s, repetitions %d to %d in %.0f s\n", WPF, first(repetitions), last(repetitions), seconds); flush(stdout)

end
rmprocs(workers())



# Average cost of each method in every setting with its standard error. The cost in % of the
# oracle's has the standard error of the paired difference, and so has the difference from WPF11 in
# % of the cost of WPF11.
results = reduce(vcat, [deserialize("$results_folder/$file") for file in readdir(results_folder) if endswith(file, ".jls")])
sem(x) = std(x) / sqrt(length(x))
methods = ["Oracle", "SAA", "Last demand", "Windowing", "Smoothing", "DLBA", "Kalman filter", "WPF11", "WPF22"]
summary_rows = []
for setting in settings

        costs = Dict(method => Dict(row.repetition => row.cost for row in results if row.setting == setting && row.method == method) for method in methods)
        for method in methods

                # Repetitions that are finished for this method.
                repetitions = sort(collect(intersect(keys(costs[method]), keys(costs["WPF11"]))))
                if isempty(repetitions); continue; end
                cost, oracle, WPF11 = [[costs[m][repetition] for repetition in repetitions] for m in (method, "Oracle", "WPF11")]

                # Ratio of average costs r = mean(cost) / mean(oracle) and the standard error of 100 / r.
                ratio = mean(cost) / mean(oracle)
                push!(summary_rows, (dimensions = setting[1], modes = setting[2], shift_size = setting[3], method = method, repetitions = length(repetitions),
                                     average_cost = mean(cost), standard_error = sem(cost),
                                     performance = 100 / ratio, performance_standard_error = 100 * sem(cost - ratio * oracle) / mean(oracle) / ratio^2,
                                     difference = 100 * mean(cost - WPF11) / mean(WPF11), difference_standard_error = 100 * sem(cost - WPF11) / mean(WPF11)))

        end

end
CSV.write("data/train-and-test-newsvendor.tsv", summary_rows, delim = '\t')
