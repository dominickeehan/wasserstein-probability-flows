using Random, Printf, JuMP, COPT
include("dro-pricing.jl"); include("../weights.jl")
Random.seed!(1); worst_x, worst_v = 0.0, 0.0
# Worst-case probability of a sale as a linear program that moves mass between past prices and a fine grid of outcomes.
function program(v, q, ε, x)

        ζ = sort(unique([v; x - 1e-7; x; collect(0:0.25:15)])); P = Model(COPT.Optimizer); set_silent(P)
        @variable(P, γ[eachindex(v), eachindex(ζ)] >= 0)
        @constraint(P, [i in eachindex(v)], sum(γ[i, :]) == q[i])
        @constraint(P, sum(γ[i, j] * abs(v[i] - ζ[j]) for i in eachindex(v), j in eachindex(ζ)) <= ε)
        @objective(P, Min, sum(γ[i, j] for i in eachindex(v), j in eachindex(ζ) if ζ[j] >= x)); optimize!(P)

        return objective_value(P)
end
for trial in 1:60

        K = rand(1:6); v = sort(unique(round.(1 .+ 9 .* rand(K), digits = 2))); q = rand(length(v)); q ./= sum(q); c = rand() * v[end]; ε = trial % 6 == 0 ? 0.0 : 10.0^(-3 + 3.5 * rand())
        x, value = W1_DRO_price(v, q, ε, c); if isinf(x); x = v[end]; value = 0.0; end
        global worst_v = max(worst_v, abs(value - (x - c) * program(v, q, ε, x - 1e-9)))
        global worst_x = max(worst_x, maximum((z - c) * program(v, q, ε, z) for z in [range(c, v[end], length = 60); v .- 1e-6]) - value)

end
@printf("worst-case profit against the linear program, largest difference %.1e, largest gain from any of 60 other prices %.1e\n", worst_v, worst_x)
println("DLBA weights against the repository, largest difference ", maximum(maximum(abs, W1_DLBA_weights(T, r) .- DLBA_W1_DRO_weights(1:T, r, nothing)) for T in (10, 60, 160), r in (0.0, 0.003, 0.02, 0.1, 0.4)))
println("one price 9, cost 4.5, ε 0.1: ", W1_DRO_price([9.0], [1.0], 0.1, 4.5), ", formula ", 9 - sqrt(4.5 * 0.1))
