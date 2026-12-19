using CSV, Dates
using Plots, Measures

# Plots the data from the source/pricing/pricing-example.jl script.

include("plot-sizing.jl")

data = CSV.File("data/pricing-example.tsv")
weeks = data.week
prices = data.price

# Test weeks and the WPF weights that price the week after each of them.
decisions = [Date(string(name)[8:end]) for name in propertynames(data) if startswith(string(name), "weight")]
weights = [getproperty(data, Symbol("weight $decision")) for decision in decisions]
colors = palette(:tab10)[1:length(decisions)]
markershapes = [:circle, :diamond, :utriangle, :rect][1:length(decisions)]



default() # Reset plot settings to defaults.

# Widths, left to right: 35.32 for the y-axis titles and tick labels, 382.33 for the plot boxes, and
# 35.32 left blank, so that the plot boxes are centred on the page and fill the 452.97 width of the
# text column. Heights, top to bottom: 6.68 for the top tick label to stick out into, 160 for each
# plot box (as in every figure) with 36.05 between them for the x-axis title and tick labels of the
# upper box and the top tick label of the lower box, and 29.37 for the x-axis title and tick labels
# (see plot-sizing.jl).
# The sqrt(3) conversion means that (35.32 + 382.33 + 35.32, 6.68 + 160 + 36.05 + 160 + 29.37) is
# the size of the plot in points to specify in latex to correctly size the embedded fonts.
gr(size = (35.32 + 382.33 + 35.32, 6.68 + 160 + 36.05 + 160 + 29.37) .* sqrt(3))
fontfamily = "Computer Modern" # Close to Latin Modern.
default(framestyle = :box,
        grid = true,
        gridlinewidth = 0.5,
        gridalpha = 0.075,
        tick_direction = :in,
        xminorticks = 0,
        yminorticks = 0,
        fontfamily = fontfamily,
        titlefont = Plots.font(fontfamily, pointsize = 12), # Slight over emphasis on axis labels.
        guidefont = Plots.font(fontfamily, pointsize = 12), # Slight over emphasis on axis labels.
        legendfont = Plots.font(fontfamily, pointsize = 11),
        tickfont = Plots.font(fontfamily, pointsize = 10)) # Slight under emphasis on tick labels.

# Weekly prices, held from each Saturday to the next.
months = Date(2024, 7):Month(6):Date(2026, 1)
upper = plot(weeks,
             prices,
             seriestype = :steppost,
             xlabel = "Time",
             ylabel = "Price (\$)",
             xticks = (months, Dates.format.(months, "u yyyy")),
             xlims = (weeks[1] - Week(2), weeks[end] + Week(2)),
             yticks = 4:1:8,
             ylims = (3.5, 8),
             color = :black,
             linewidth = 1,
             label = nothing)

# Test weeks on the price path, in the colours of their weights below.
for (j, decision) in enumerate(decisions)

        t = findfirst(==(decision), weeks)
        scatter!(upper,
                 [weeks[t]],
                 [prices[t]],
                 markershape = markershapes[j],
                 markersize = 4,
                 markercolor = colors[j],
                 markerstrokewidth = 0,
                 label = nothing)

end

# WPF weights of the past weeks at each test week, on the same time axis as the prices. Weeks with no
# weight are left out.
lower = plot(xlabel = "Time",
             ylabel = "Probability (%)",
             xticks = (months, Dates.format.(months, "u yyyy")),
             xlims = (weeks[1] - Week(2), weeks[end] + Week(2)),
             yticks = 0:20:80,
             ylims = (0, 85),
             legend = :topleft)
for (j, decision) in enumerate(decisions)

        weighted = findall(>(1e-6), weights[j])
        plot!(lower,
              weeks[weighted],
              100 .* weights[j][weighted],
              seriestype = :sticks,
              color = colors[j],
              linewidth = 1,
              marker = markershapes[j],
              markersize = 4,
              markercolor = colors[j],
              markerstrokewidth = 0,
              label = Dates.format(decision, "d u yyyy"))

end

plt = plot(upper, lower, layout = (2, 1))
place_stacked_plot_boxes!(plt, left = 35.32, right = 35.32, top = 6.68, gap = 36.05, bottom = 29.37)

display(plt)
savefig(plt, "figures/pricing-example.pdf")
