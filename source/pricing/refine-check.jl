using Random, Printf, JuMP, COPT
include("refine-functions.jl"); include("../weights.jl"); include("../time-varying-WPF-weights.jl"); Random.seed!(2)
function program(v, q, ε, x)

        ζ = sort(unique([v; x - 1e-7; x; collect(0:0.25:15)])); P = Model(COPT.Optimizer); set_silent(P); @variable(P, γ[eachindex(v), eachindex(ζ)] >= 0)
        @constraint(P, [i in eachindex(v)], sum(γ[i, :]) == q[i]); @constraint(P, sum(γ[i, j] * (v[i] - ζ[j])^2 for i in eachindex(v), j in eachindex(ζ)) <= ε^2)
        @objective(P, Min, sum(γ[i, j] for i in eachindex(v), j in eachindex(ζ) if ζ[j] >= x)); optimize!(P); return objective_value(P)
end
value_gap, better = 0.0, 0.0
for trial in 1:60
        K = rand(1:6); v = sort(unique(round.(1 .+ 9 .* rand(K), digits = 2))); q = rand(length(v)); q ./= sum(q); c = 0.8 * rand() * v[end]; ε = trial % 6 == 0 ? 0.0 : 10.0^(-2.5 + 3 * rand()); x, z = W2_DRO_price(v, q, ε, c); if isinf(x); x, z = v[end], 0.0; end
        global value_gap = max(value_gap, abs(z - max(0.0, (x - c) * program(v, q, ε, x - 1e-9)))); global better = max(better, maximum((y - c) * program(v, q, ε, y) for y in [range(c, v[end], length = 60); v .- 1e-6]) - z)
end
@printf("W2-DRO against the linear program: largest difference %.1e, largest gain from 60 other prices %.1e\n", value_gap, better)
f(w, r) = (a = length(w):-1:1; (1 - r * sqrt(sum(w .* a .^ 2)))^4 / sum(abs2, w)); for T in (10, 60, 160), r in (0.003, 0.02, 0.1, 0.4); a, b = W2_DLBA_weights(T, r), DLBA_W2_DRO_weights(1:T, r, nothing); @printf("T %d ρ/ε %.3f: largest weight difference %.1e, objective ours %.6g repository %.6g\n", T, r, maximum(abs, a .- b), f(a, r), f(b, r)); end
levels = [3.0, 4.0, 5.0, 5.5]; gap1, gap2 = 0.0, 0.0
for trial in 1:10
        p = Float64[]; while length(p) < 40; append!(p, fill(rand(levels), rand(1:5))); end; v, n, starts = price_runs(p); λ0 = 10.0^(rand() * 2 - 1); λk = λ0 .* rand(length(v) - 1); full = fill(λ0, length(p) - 1); full[starts[2:end] .- 1] .= λk
        level(w, x) = [sum(w[x .== z]) for z in levels]; a = varying_WPF(v, n, λk)[1]; b = time_varying_WPF_weights(p, full, (x, y) -> abs(x - y)); global gap1 = max(gap1, maximum(abs, level(a, v) .- level(b, p)))
        a = varying_WPF(v, n, fill(λ0, length(v) - 1))[1]; D = [abs(x - y) for x in v, y in v]; global gap2 = max(gap2, maximum(abs, a .- run_weights(D, λ0, n)))
end
@printf("varying λ on runs against the full problem %.1e, constant λ against WPF11 %.1e\n", gap1, gap2)
