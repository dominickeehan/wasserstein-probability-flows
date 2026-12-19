# Methods and per-product scores shared by the reports of screen-rival-price.jl.
families = ["SAA", "windowing", "smoothing", "WPF11", "WPF22"]
methods = families
columns = ["last"; "regular"; methods]
short = Dict("last" => "last", "regular" => "regular", "SAA" => "SAA", "windowing" => "window", "smoothing" => "smooth", "WPF11" => "WPF11", "WPF22" => "WPF22")
warm = 25
rules = ["fixed", "tracking"]
last_best(v) = findlast(==(maximum(v)), v)

# Per product the tuned and hindsight regret of every method, the regret of SAA all and the
# clairvoyant's profit.
function scores(out, s, rule, h, lag)
        n = size(out["SAA"], 1)
        scored = (warm + 1):n
        best = sum(out["clairvoyant"][scored, 1, s, rule, h])
        row = Dict{String, Float64}("clairvoyant" => best)
        for m in ["SAA all", "last", "regular"]; row[m] = best - sum(out[m][scored, 1, s, rule, h]); end
        for m in methods
                nest = "SAA"
                P = startswith(m, "SAA") ? out[m][:, :, s, rule, h] : hcat(out[m][:, :, s, rule, h], out[nest][:, 1, s, rule, h])
                picks = [d <= lag ? size(P, 2) : last_best(vec(sum(P[1:(d - lag), :], dims = 1))) for d in 1:n]
                row[m] = best - sum(P[d, picks[d]] for d in scored)
                row[m * " hindsight"] = best - maximum(sum(P[scored, :], dims = 1))
        end
        return row
end

