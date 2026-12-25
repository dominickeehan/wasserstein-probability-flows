using CSV
using Plots, Measures

# Plots the data from the source/dairy/forecasting-example.jl script.

include("plot-sizing.jl")

data = CSV.File("data/forecasting-example.tsv")
products = [:AMF, :BUT, :BMP, :SMP, :WMP]

# Time of each auction in years, from its month and its place among the auctions of that month.
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
year_and_month(date) = (parse(Int, date[end-1:end]) + 2000, findfirst(==(date[1:3]), month_names))
place(t) = count(==(data.date[t]), data.date[1:t]) - 1
times = [year + (month - 1 + place(t)/count(==(data.date[t]), data.date))/12 for (t, (year, month)) in enumerate(year_and_month.(data.date))]

# Test auctions and the WPF weights behind the forecast made at each of them.
decisions = [string(name)[8:end] for name in propertynames(data) if startswith(string(name), "weight")]
weights = [getproperty(data, Symbol("weight $decision")) for decision in decisions]
decision_auctions = [findlast(>(0), w) for w in weights]
colors = [:black, palette(:tab10)[7]]
markershapes = [:circle, :diamond]



default() # Reset plot settings to defaults.

# Widths, left to right: 30.86 for the y-axis titles and tick labels, 391.25 for the plot boxes, and
# 30.86 left blank, so that the plot boxes are centred on the page and fill the 452.97 width of the
# text column. Heights, top to bottom: 6.68 for the top tick label to stick out into, 160 for each
# plot box (as in every figure) with 36.05 between them for the x-axis title and tick labels of the
# upper box and the top tick label of the lower box, and 29.37 for the x-axis title and tick labels
# (see plot-sizing.jl).
# The sqrt(3) conversion means that (30.86 + 391.25 + 30.86, 6.68 + 160 + 36.05 + 160 + 29.37) is
# the size of the plot in points to specify in latex to correctly size the embedded fonts.
gr(size = (30.86 + 391.25 + 30.86, 6.68 + 160 + 36.05 + 160 + 29.37) .* sqrt(3))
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

# Auction prices of the five products.
upper = plot(xlabel = "Time (year)",
             ylabel = "Price (k\$/t)",
             xticks = 2011:3:2026,
             xlims = (2010.4, 2027.1),
             yticks = 2:2:8,
             ylims = (1, 9),
             legend = :topleft,
             legend_columns = 5)
for (k, product) in enumerate(products)

        plot!(upper,
              times,
              getproperty(data, product) ./ 1000,
              seriestype = :steppost,
              color = palette(:tab10)[k],
              linewidth = 1,
              label = string(product))

end
vline!(upper, permutedims(times[decision_auctions]), color = permutedims(colors), linewidth = 1, linestyle = :dash, label = nothing) # Test auctions.

# WPF weights of the past auctions at each test auction, on the same time axis as the prices. Auctions
# with no weight are left out.
lower = plot(xlabel = "Time (year)",
             ylabel = "Probability (%)",
             xticks = 2011:3:2026,
             xlims = (2010.4, 2027.1),
             yticks = 0:1:3,
             ylims = (0, 3.4),
             legend = :topright)
for (j, decision) in enumerate(decisions)

        weighted = findall(>(1e-4), weights[j])
        plot!(lower,
              times[weighted],
              100 .* weights[j][weighted],
              seriestype = :sticks,
              color = colors[j],
              linewidth = 0.5,
              marker = markershapes[j],
              markersize = 3,
              markercolor = colors[j],
              markerstrokewidth = 0,
              label = replace(decision, "-" => " 20"))

end
vline!(lower, permutedims(times[decision_auctions]), color = permutedims(colors), linewidth = 1, linestyle = :dash, label = nothing) # Test auctions.

plt = plot(upper, lower, layout = (2, 1))
place_stacked_plot_boxes!(plt, left = 30.86, right = 30.86, top = 6.68, gap = 36.05, bottom = 29.37)

display(plt)
savefig(plt, "figures/forecasting-example.pdf")
