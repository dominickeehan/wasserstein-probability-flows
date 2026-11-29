using CSV
using Plots, Measures

# Plots the data from the train-and-test-nonstationarity-newsvendor.jl script.

include("plot-sizing.jl")

results = collect(CSV.File("data/train-and-test-nonstationarity-newsvendor.csv"))

Modes = 1:3
window = 50  # Parameter tuning window of the results to plot.
shift_sizes = sort(unique(row.shift_size for row in results))
methods = ["SAA", "Smoothing", "WPF"]  # DLBA is left out for now as it is slow to tune.

# Average cost of the oracle as a percentage of the average cost of each method. Each row stores the
# percentage above the oracle 100 (r - 1) where r is the ratio of the average costs, so the
# percentage is 100 / r and its standard error is that of the paired differences divided by r^2.
row(method, modes, shift_size) = only(row for row in results if row.method == method && row.modes == modes && row.shift_size == shift_size && row.window == window)
cost_ratios(method, modes) = [1 + row(method, modes, shift_size).excess / 100 for shift_size in shift_sizes]
percentages_of_oracle(method, modes) = 100 ./ cost_ratios(method, modes)
standard_errors(method, modes) = [row(method, modes, shift_size).excess_sem for shift_size in shift_sizes] ./ cost_ratios(method, modes) .^ 2



default() # Reset plot settings to defaults.

# Widths, left to right: 39.33 for the y-axis title and tick labels, three 114.1 plot boxes 16
# apart, and 39.33 left blank, so that the plot boxes are centred on the page and fill the 452.97
# width of the text column. Heights, top to bottom: 20.02 for the plot titles, 160 for the plot
# boxes (as in every figure), and 29.37 for the x-axis titles and tick labels (see plot-sizing.jl).
# The sqrt(3) conversion means that (39.33 + 114.1 + 16 + 114.1 + 16 + 114.1 + 39.33, 20.02 + 160 + 29.37)
# is the size of the plot in points to specify in latex to correctly size the embedded fonts.
gr(size = (39.33 + 114.1 + 16 + 114.1 + 16 + 114.1 + 39.33, 20.02 + 160 + 29.37) .* sqrt(3))
fontfamily = "Computer Modern" # Close to Latin Modern.
default(framestyle = :box,
        grid = true,
        gridalpha = 0.075,
        tick_direction = :in,
        xminorticks = 0,
        yminorticks = 0,
        fontfamily = fontfamily,
        titlefont = Plots.font(fontfamily, pointsize = 12), # Slight over emphasis on axis labels.
        guidefont = Plots.font(fontfamily, pointsize = 12), # Slight over emphasis on axis labels.
        legendfont = Plots.font(fontfamily, pointsize = 11),
        tickfont = Plots.font(fontfamily, pointsize = 10)) # Slight under emphasis on tick labels.

colors = Dict("SAA" => palette(:tab10)[7], "Smoothing" => palette(:tab10)[9], "DLBA" => palette(:tab10)[1], "WPF" => palette(:tab10)[2])
linestyles = Dict("SAA" => :dashdot, "Smoothing" => :dot, "DLBA" => :solid, "WPF" => :dash)
linewidths = Dict("SAA" => 1.0, "Smoothing" => 1.2, "DLBA" => 1.0, "WPF" => 1.0) # Slight over emphasis to make up for linestyles.
markershapes = Dict("SAA" => :pentagon, "Smoothing" => :star4, "DLBA" => :circle, "WPF" => :diamond)
markersizes = Dict("SAA" => 4.0, "Smoothing" => 6.0, "DLBA" => 4.0, "WPF" => 4.0)
fillalpha = 0.1 # Standard-error bands.

panes = []

for modes in Modes

        plt = plot(title = modes == 1 ? "\$n = 1\$ mode" : "\$n = $modes\$ modes",
                   xlabel = "Shift size, \$ρ\$",
                   ylabel = modes == Modes[begin] ? "Performance (% of oracle)" : "",
                   xticks = shift_sizes,
                   yticks = 0:20:100,
                   yformatter = modes == Modes[begin] ? :auto : _ -> "", # Shared y-axis so only put tick numbers on the left pane.
                   legend = modes == Modes[end] ? :bottomright : false) # Legend only on the right pane.

        # Line and marker styles of the single item newsvendor figure of the DLBA paper.
        for method in methods
                plot!(plt,
                      shift_sizes,
                      percentages_of_oracle(method, modes),
                      ribbon = standard_errors(method, modes),
                      fillalpha = fillalpha,
                      color = colors[method],
                      linestyle = linestyles[method],
                      linewidth = linewidths[method],
                      markershape = markershapes[method],
                      markersize = markersizes[method],
                      markerstrokewidth = 0.0,
                      label = modes == Modes[end] ? method * " " : false) # Trailing space as GR draws the legend frame too narrow.

        end

        # Tight axis limits.
        xlims!(plt, (shift_sizes[begin], shift_sizes[end]))
        ylims!(plt, (0, 100))

        push!(panes, plt)

end

triptych_plt = plot(panes..., layout = (1, 3), link = :y)

place_plot_boxes!(triptych_plt, left = 39.33, gap = 16, right = 39.33, top = 20.02, bottom = 29.37)

display(triptych_plt)
savefig(triptych_plt, "figures/train-and-test-nonstationarity-newsvendor.pdf")
