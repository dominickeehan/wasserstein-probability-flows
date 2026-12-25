using Serialization, CSV, LinearAlgebra, Printf
include("../sparse-interior-point-WPF-weights.jl")

# Published values of one data set and the WPF11 weights behind its forecasts at a few test periods, with
# the VAR order, form and λ tuned in its saved run of gdt-var-tuned-order.jl, for the
# plot-forecasting-example.jl script. ARGS are the data set, the look-ahead and the test periods.
# julia source/dairy/forecasting-example.jl wb-grains-first 72 500 560 620 680
BLAS.set_num_threads(1)
name, L, decisions = ARGS[1], parse(Int, ARGS[2]), parse.(Int, ARGS[3:end])
rows = collect(CSV.File("data/forecasting/ten-data-sets/$name.csv"))
series = collect(propertynames(rows[1])[2:end])
unit = name == "gdt-dairy" ? 1000 : 1
prices = [Float64[getproperty(row, s) for s in series]/unit for row in rows]
dates = [string(row.Date) for row in rows]
run = deserialize("temp/dairy/out-gdt-var-tuned-order-screen-$name.jls")
T = length(prices); test_start = T ÷ 2 + 1

# Weight on each row of the VAR, saved at the last period of the row (the period that the row predicts).
weights = zeros(T, length(decisions))
for (j, o) in enumerate(decisions)

        form, p, λ = run.candidates["WPF11"][run.picks[(L, "WPF11")][o - test_start + 1]]
        X = form == "logs" ? [log.(x) for x in prices] : prices
        observations = [reduce(vcat, X[t-p+1:t+1]) for t in p:o-1]
        costs = [norm(a - b, 1) for a in observations, b in observations]
        n = length(observations)
        w = λ == Inf ? fill(1/n, n) : λ == 0 ? [zeros(n - 1); 1.0] : max.(interior_point_WPF_path(costs, [λ])[1], 0)
        weights[p+1:o, j] = w/sum(w)
        kept = sum(w)^2/sum(abs2, w)
        half, latest = sum(weights[1:o÷2, j]), sum(weights[max(1, o-59):o, j])
        @printf("%s (period %d): %s, order %d, λ = %.3g, effective sample size %.0f of %d, %.0f%% on the older half, %.0f%% on the latest 60 periods, largest weight %.1f%%\n",
                dates[o], o, form, p, λ, kept, n, 100half, 100latest, 100maximum(weights[:, j]))

end

open("data/forecasting-example.tsv", "w") do file
        println(file, join(["date"; string.(series); ["weight " * dates[o] for o in decisions]], "\t"))
        for t in 1:T; println(file, join([dates[t]; unit .* prices[t]; round.(weights[t, :], digits = 6)], "\t")); end
end
