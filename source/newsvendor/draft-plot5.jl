using Plots, Measures
include("../plot-sizing.jl")
using Serialization, Statistics
# usage: julia draft-plot4.jl tag underage out.pdf
settings, problems, jobs, out = deserialize(joinpath(@__DIR__, "screen2-$(ARGS[1]).jls"))
underage, outfile = parse(Float64, ARGS[2]), ARGS[3]
probs(modes) = ones(Int, modes)
column = Dict("SAA" => 2, "Last demand" => 3, "Smoothing" => 5, "DLBA" => 6, "Kalman filter" => 7, "WPF11" => 8, "WPF22" => 9)
j = findfirst(p -> p[1] == underage, problems)
mode_counts = 1:3
shift_sizes = 0:2:10
methods = ["SAA", "Last demand", "Smoothing", "DLBA", "Kalman filter", "WPF11", "WPF22"]
labels = Dict("SAA" => "SAA", "Last demand" => "Last demand", "Smoothing" => "Smoothing", "DLBA" => "DLBA", "Kalman filter" => "Kalman filter", "WPF11" => "WPF\$_1^1\$", "WPF22" => "WPF\$_2^2\$")
function entry(method, modes, ρ)
        A = stack([out[i][j, :] for i in eachindex(jobs) if jobs[i][1].probs == probs(modes) && jobs[i][1].ρ == ρ && jobs[i][1].dims == 10])
        c, o = A[column[method], :], A[1, :]; r = mean(c) / mean(o)
        100 / r, 100 * std(c - r * o) / sqrt(length(c)) / mean(o) / r^2
end
performances(method, modes) = [entry(method, modes, ρ)[1] for ρ in shift_sizes]
standard_errors(method, modes) = [entry(method, modes, ρ)[2] for ρ in shift_sizes]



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
        legendfont = Plots.font(fontfamily, pointsize = 9), # Small enough for six methods in one pane.
        tickfont = Plots.font(fontfamily, pointsize = 10)) # Slight under emphasis on tick labels.

colors = Dict("SAA" => palette(:tab10)[7], "Last demand" => palette(:tab10)[8], "Smoothing" => palette(:tab10)[9], "DLBA" => palette(:tab10)[1], "Kalman filter" => palette(:tab10)[3], "WPF11" => palette(:tab10)[2], "WPF22" => palette(:tab10)[4])
linestyles = Dict("SAA" => :dashdot, "Last demand" => :dashdotdot, "Smoothing" => :dot, "DLBA" => :solid, "Kalman filter" => :solid, "WPF11" => :dash, "WPF22" => :solid)
linewidths = Dict("SAA" => 1.0, "Last demand" => 1.0, "Smoothing" => 1.2, "DLBA" => 1.0, "Kalman filter" => 1.0, "WPF11" => 1.0, "WPF22" => 1.0) # Slight over emphasis to make up for linestyles.
markershapes = Dict("SAA" => :pentagon, "Last demand" => :rect, "Smoothing" => :star4, "DLBA" => :circle, "Kalman filter" => :utriangle, "WPF11" => :diamond, "WPF22" => :dtriangle)
markersizes = Dict("SAA" => 4.0, "Last demand" => 3.0, "Smoothing" => 6.0, "DLBA" => 4.0, "Kalman filter" => 4.0, "WPF11" => 4.0, "WPF22" => 4.0)
fillalpha = 0.1 # Standard-error bands.

panes = []

for modes in mode_counts

        plt = plot(title = modes == 1 ? "\$n = 1\$ mode" : "\$n = $modes\$ modes",
                   xlabel = "Shift size, \$ρ\$",
                   ylabel = modes == mode_counts[begin] ? "Performance (% of oracle)" : "",
                   xticks = (shift_sizes, ["0", "2", "4", "6", "8", "10 "]),
                   yticks = 0:20:100,
                   yformatter = modes == mode_counts[begin] ? :auto : _ -> "", # Shared y-axis so only put tick numbers on the left pane.
                   legend = modes == 1 ? false : :bottomleft) # Legend split over the two panes with room for it.

        for method in methods
                plot!(plt,
                      shift_sizes,
                      performances(method, modes),
                      ribbon = standard_errors(method, modes),
                      fillalpha = fillalpha,
                      color = colors[method],
                      linestyle = linestyles[method],
                      linewidth = linewidths[method],
                      markershape = markershapes[method],
                      markersize = markersizes[method],
                      markerstrokewidth = 0.0,
                      label = false)

        end

        # Legend entries without the lines and bands. Drawn using hidden points outside of the axis limits.
        if modes > 1
                for method in (modes == 2 ? methods[1:4] : ["WPF11", "Kalman filter", "WPF22"])
                        scatter!(plt,
                                 [-10.0, -11.0],
                                 [-10.0, -11.0],
                                 color = colors[method],
                                 markershape = markershapes[method],
                                 markersize = markersizes[method],
                                 markerstrokewidth = 0.0,
                                 label = labels[method] * " ") # Trailing space as GR draws the legend frame too narrow.

                end
        end

        # Tight axis limits.
        xlims!(plt, (shift_sizes[begin], shift_sizes[end]))
        ylims!(plt, (0, 100))

        push!(panes, plt)

end

triptych_plt = plot(panes..., layout = (1, 3), link = :y)

place_plot_boxes!(triptych_plt, left = 39.33, gap = 16, right = 39.33, top = 20.02, bottom = 29.37)

savefig(triptych_plt, outfile)
