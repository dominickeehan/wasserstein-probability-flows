using CSV, Printf

# Tabulates the results of sweep-ex-post-return-processes-portfolio.jl for one of its stages. Prints
# a table for each problem with each method's regret for each process (SAA at 100 and the oracle at
# 0) and the lead of WPF11 and WPF22 over the better of windowing and smoothing with its standard
# error. Run as julia source/tabulate-ex-post-return-processes-portfolio.jl shifts for that stage.



stage = ARGS[1]
rows = collect(CSV.File("data/ex-post-return-processes-portfolio-$(stage).csv"))
methods = ["Windowing", "Smoothing", "WPF11", "WPF22"]

# Processes and problems in the order of the results file.
processes = unique([(row.process, coalesce(row.level, "")) for row in rows])
problems = unique([(row.ρ, row.α) for row in rows])



# One table for each problem. Costs are those of SAA and the oracle. A star marks a lead of more
# than two standard errors.
for (ρ, α) in problems

        @printf("\nρ = %.1f, α = %.3g\n", ρ, α)
        @printf("%-26s %-26s %8s %8s |", "process", "level", "SAA", "oracle")
        for method in methods; @printf(" %9s", method); end
        @printf(" | %16s %16s\n", "WPF11 lead", "WPF22 lead")

        for (process, level) in processes

                result(method) = only(row for row in rows if row.process == process && coalesce(row.level, "") == level && row.ρ == ρ && row.α == α && row.method == method)
                @printf("%-26s %-26s %8.3f %8.3f |", process, level, result("SAA").cost, result("Oracle").cost)
                for method in methods; @printf(" %9.1f", result(method).regret); end
                print(" |")
                for method in ["WPF11", "WPF22"]
                        row = result(method)
                        @printf(" %+9.1f ± %3.1f%s", row.lead, row.lead_sem, row.lead > 2 * row.lead_sem ? "*" : " ")
                end
                println()

        end
end
