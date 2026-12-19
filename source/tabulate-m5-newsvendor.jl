using Serialization, Statistics, Printf, CSV

# Tabulates the M5 screens of ex-post-m5-newsvendor.jl in temp/m5/out. Prints one table of the
# newsvendor cost at a critical ratio with SAA = 100. Each entry is the mean over a setting's series
# of a method's cost with its best fixed parameter in hindsight (ex post) or with its parameter
# tuned on the earlier targets (tuned). Both score the targets after a burn-in of a quarter of
# them. The counts are the series where WPF11 or WPF22 is below smoothing. Every setting, series,
# critical ratio and method is also saved to data/ex-post-m5-newsvendor.csv. Run as
# julia source/tabulate-m5-newsvendor.jl [τ] [ex-post|tuned] [pattern].



const τ = length(ARGS) > 0 ? parse(Float64, ARGS[1]) : 0.8
const mode = length(ARGS) > 1 ? ARGS[2] : "ex-post"
const pattern = length(ARGS) > 2 ? ARGS[3] : ""

# Cost of the methods in columns over the targets after the burn-in of L (targets × parameters).
function cost(L, columns, mode)

        burn = size(L, 1) ÷ 4
        if mode == "ex-post"; return minimum(vec(sum(L[burn + 1:end, columns], dims = 1))); end
        running = vec(sum(L[1:burn, columns], dims = 1))
        total = 0.0
        for k in burn + 1:size(L, 1); total += L[k, columns[argmin(running)]]; running .+= L[k, columns]; end

        return total
end



# Table at one critical ratio and mode.
files = sort([f for f in readdir("temp/m5/out") if endswith(f, ".jls") && occursin(pattern, f)])
methods = ["SAA", "windowing", "smoothing", "WPF11", "WPF22"]
@printf("%-58s %7s %7s %7s %7s  %8s %8s\n", "τ = $τ, $mode, SAA = 100", "window", "smooth", "WPF11", "WPF22", "11<sm", "22<sm")
for f in files
        o = deserialize("temp/m5/out/$f")
        s = findfirst(≈(τ), o.τs)
        scores = Dict(m => [cost(r.losses[:, :, s], findall(==(m), o.method_names), mode) for r in o.results] for m in methods)
        ratio(m) = 100 * scores[m] ./ scores["SAA"]
        @printf("%-58s %7.1f %7.1f %7.1f %7.1f  %5d/%-2d %5d/%-2d\n", replace(f, ".jls" => ""), mean(ratio("windowing")), mean(ratio("smoothing")), mean(ratio("WPF11")), mean(ratio("WPF22")),
                sum(ratio("WPF11") .< ratio("smoothing")), length(o.results), sum(ratio("WPF22") .< ratio("smoothing")), length(o.results))
end

# Scores of every setting, series, critical ratio and method with SAA = 100.
rows = []
for f in sort([f for f in readdir("temp/m5/out") if endswith(f, ".jls")])
        o = deserialize("temp/m5/out/$f")
        for r in o.results, (s, ratio) in enumerate(o.τs), m in unique(o.method_names)
                L = r.losses[:, :, s]
                columns = findall(==(m), o.method_names)
                push!(rows, (setting = replace(f, ".jls" => ""), series = r.name, critical_ratio = ratio, method = m,
                             ex_post = 100 * cost(L, columns, "ex-post") / cost(L, [1], "ex-post"), tuned = 100 * cost(L, columns, "tuned") / cost(L, [1], "tuned")))
        end

end
CSV.write("data/ex-post-m5-newsvendor.csv", rows)
