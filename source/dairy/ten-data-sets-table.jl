include("tune-again.jl")

# Results table of the paper's ten data sets from the saved runs. Orders 1 and 2 and logs or raw tuned,
# every λ, whole history at the published frequency. Scores are root mean squared errors with the tuned
# SAA = 100. In each row the better WPF and the best other method are compared and the lower one is bold
# when it leads by 2 points or more with a plain paired t above 2.
# The runs are made by ten-data-sets.sh. A run without the Gaussian process (GP=no) takes the errors of the
# Gaussian process from an earlier run on the same data.
# With the argument latex it prints LaTeX rows.
# julia source/dairy/ten-data-sets-table.jl [latex]
data_sets = [("gdt-dairy", "GDT dairy auctions", "auctions", [24, 36, 48]),
             ("eu-pigs-monthly", "EU pig prices", "months", [12, 18, 24]),
             ("wb-sugar-first", "Sugar prices", "months", [48, 72, 96]),
             ("wb-grains-first", "Grain and soybean prices", "months", [48, 72, 96]),
             ("us-saving-rate-first", "US personal saving rate", "months", [48, 72, 96]),
             ("us-scrap-first", "US scrap prices", "months", [24, 36, 48]),
             ("us-credit-spreads-first", "US credit and term spreads", "months", [24, 36, 48]),
             ("us-housing-starts-first", "US housing starts", "months", [24, 36, 48]),
             ("us-capacity-use-first", "US capacity utilisation", "months", [24, 36, 48]),
             ("wb-energy-first", "Crude oil and natural gas prices", "months", [48, 72, 96])]
latex = "latex" in ARGS
others, flows = ["SAA", "Windowing", "Smoothing", "GP on time", "No change"], ["WPF11", "WPF22"]
latex || println("| Data set | History | Ahead | ", join([others; flows], " | "), " | t |")
latex || println("|---|---|---|", "---|"^8)
for (name, label, unit, lengths) in data_sets

        run = deserialize("temp/dairy/out-gdt-var-tuned-order-screen-$name.jls")
        scores = tuned(run, (method, c) -> c[2] in (1, 2), unique(c[1] for c in run.candidates["SAA"]))
        if !all(isfinite, scores[(lengths[1], "GP on time")])
                earlier = deserialize("temp/dairy/out-gdt-var-tuned-order-screen-$(name == "us-saving-rate-first" ? "us-saving-rate" : replace(name, "-first" => "-whole")).jls")
                earlier_scores = tuned(earlier, (method, c) -> c[2] in (1, 2), unique(c[1] for c in run.candidates["SAA"]))
                for L in lengths; scores[(L, "GP on time")] = earlier_scores[(L, "GP on time")]; end
                println(stderr, name, " same dates ", run.dates == earlier.dates, ", largest SAA difference ", maximum(maximum(abs.(scores[(L, "SAA")] ./ earlier_scores[(L, "SAA")] .- 1)) for L in lengths))
        end
        for L in lengths

                relative = Dict(l => 100*sqrt(sum(scores[(L, l)])/sum(scores[(L, "SAA")])) for l in [others; flows])
                other, flow = argmin(l -> relative[l], others), argmin(l -> relative[l], flows)
                t = paired_t(scores[(L, other)] - scores[(L, flow)])
                clear = abs(relative[other] - relative[flow]) >= 2 && abs(t) > 2
                best = clear ? (relative[flow] < relative[other] ? flow : other) : ""
                cells = [l == best ? @sprintf("**%.1f**", relative[l]) : @sprintf("%.1f", relative[l]) for l in [others; flows]]
                first_row = L == lengths[1]
                if latex
                        bold = [l == best ? @sprintf("\\textbf{%.1f}", relative[l]) : @sprintf("%.1f", relative[l]) for l in [others; flows] if l != "SAA"]
                        println(first_row ? label : "", " & $L & ", join(bold, " & "), @sprintf(" & \$%.1f\$ \\\\", t), L == lengths[end] ? "\n\\addlinespace" : "")
                        continue
                end
                println("| ", first_row ? label : "", " | ", first_row ? "$(length(run.dates)) $unit, $(name == "gdt-dairy" ? "2010 to 2026" : run.dates[1][1:4] * " to " * run.dates[end][1:4])" : "", " | $L | ", join(cells, " | "), @sprintf(" | %+.1f |", t))

        end

end
