include("tune-again.jl")

# Scores of a saved run of ten-data-sets.sh by blocks of years of the date forecast, as root mean squared errors
# with the SAA of all years = 100, and its scores without the forecasts made in or for given years (SAA of
# the forecasts kept = 100). Orders 1 and 2 and the form tuned, every λ.
# julia source/dairy/ten-data-sets-by-years.jl us-saving-rate-first "48 72 96" 5 2020 2021
run = deserialize("temp/dairy/out-gdt-var-tuned-order-screen-$(ARGS[1]).jls")
lengths, block, first_left, last_left = parse.(Int, split(ARGS[2])), parse(Int, ARGS[3]), parse(Int, ARGS[4]), parse(Int, ARGS[5])
labels = ["SAA", "Windowing", "Smoothing", "WPF11", "WPF22", "GP on time", "No change"]
scores = tuned(run, (method, c) -> c[2] in (1, 2), unique(c[1] for c in run.candidates["SAA"]))
all(isfinite, scores[(lengths[1], "GP on time")]) || filter!(!=("GP on time"), labels) # Runs with GP=no.
T = length(run.dates); test_start = T ÷ 2 + 1
year(t) = parse(Int, run.dates[t][1:4])
for L in lengths

        origins = collect(test_start:T-L)
        total = sqrt(sum(scores[(L, "SAA")])/length(origins))
        @printf("\n%d periods ahead\n| %-36s | %-9s | %s |\n", L, "years forecast", "forecasts", join([@sprintf("%-10s", l) for l in labels], " | "))
        for y in year(origins[1] + L):block:year(T)
                rows = findall(o -> y <= year(o + L) < y + block, origins)
                @printf("| %-36s | %9d | %s |\n", "$y to $(y + block - 1)", length(rows), join([@sprintf("%8.1f  ", 100*sqrt(sum(scores[(L, l)][rows])/length(rows))/total) for l in labels], " | "))
        end
        kept = findall(o -> !(first_left <= year(o) <= last_left) && !(first_left <= year(o + L) <= last_left), origins)
        for (name, rows) in [("all", eachindex(origins)), ("not made in or for $first_left to $last_left", kept)]
                @printf("| %-36s | %9d | %s |\n", name, length(rows), join([@sprintf("%8.1f  ", 100*sqrt(sum(scores[(L, l)][rows])/sum(scores[(L, "SAA")][rows]))) for l in labels], " | "))
        end

end
