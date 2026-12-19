using Random, Printf, JuMP, COPT
include("refine-functions.jl"); include("../weights.jl"); include("../time-varying-WPF-weights.jl"); Random.seed!(2)
function program(v, q, ε, x)

        ζ = sort(unique([v; x - 1e-7; x; collect(0:0.25:15)])); P = Model(COPT.Optimizer); set_silent(P); @variable(P, γ[eachindex(v), eachindex(ζ)] >= 0)
        @constraint(P, [i in eachindex(v)], sum(γ[i, :]) == q[i]); @constraint(P, sum(γ[i, j] * (v[i] - ζ[j])^2 for i in eachindex(v), j in eachindex(ζ)) <= ε^2)
        @objective(P, Min, sum(γ[i, j] for i in eachindex(v), j in eachindex(ζ) if ζ[j] >= x)); optimize!(P); return objective_value(P)
end
value_gap, better, zero_gap = 0.0, 0.0, 0.0
for trial in 1:120
        K = rand(1:6); v = sort(unique(round.(1 .+ 9 .* rand(K), digits = 2))); q = rand(length(v)); q ./= sum(q); c = 0.8 * rand() * v[end]
        # Radius 0 has to give the best weighted price, since the linear program's tolerance lets mass at x move below x for nothing.
        if trial % 6 == 0; x, z = W2_DRO_price(v, q, 0.0, c); global zero_gap = max(zero_gap, abs(x - best_price(v, q, c)), abs(z - maximum((y - c) * sum(q[v .>= y]) for y in v))); continue; end
        ε = 10.0^(-2 + 2.5 * rand()); x, z = W2_DRO_price(v, q, ε, c); if isinf(x); x, z = v[end], 0.0; end
        global value_gap = max(value_gap, abs(z - max(0.0, (x - c) * program(v, q, ε, x)))); global better = max(better, maximum((y - c) * program(v, q, ε, y) for y in [range(c, v[end], length = 60); v .- 1e-3]) - z)
end
@printf("W2-DRO against the linear program: largest difference %.1e, largest gain from 60 other prices %.1e, radius 0 %.1e\n", value_gap, better, zero_gap); exit()
