# DLBA W2 for the weighted VARs of gdt-var-tuned-order.jl: Wp_DRO_weights from weights.jl and the W2-DRO regression of
# fit_W2_DRO_weighted_AR1_model (dairy-price-forecastings.jl) with any number of regressors, so it also fits the VAR(2).
include("../weights.jl")

DRO_optimizer = optimizer_with_attributes(COPT.ConeOptimizer, "Logging" => 0, "LogToConsole" => 0, "BarIterLimit" => 50, "Threads" => 1, "BarThreads" => 1)

# Coefficients [A μ] minimising the worst-case weighted mean of ‖ y - μ - A x ‖^2 over the W2 ball of radius r around the weighted
# observations (x_i, y_i), as the semidefinite program of fit_W2_DRO_weighted_AR1_model. If it has no solution the conservative
# second-order cone bound min ‖ residuals ‖ + r ‖ [A I] ‖ is used, as in fit_W2_DRO_weighted_AR1_model_conservative.
function W2_DRO_fit(inputs, outputs, w, r)

        m, d = length(outputs[1]), length(inputs[1])
        Σ = sum(w[i] .* ([1.0; inputs[i]; outputs[i]]*[1.0; inputs[i]; outputs[i]]') for i in eachindex(w))
        E = eigen(Symmetric(Σ)); kept = E.values .> 1e-12*maximum(E.values)
        L = E.vectors[:, kept]*Diagonal(sqrt.(E.values[kept])); k = size(L, 2)
        model = Model(DRO_optimizer)
        @variables(model, begin
                                μ[1:m]
                                A[1:m, 1:d]
                                λ >= 0
                                S[1:k, 1:k], Symmetric
                          end)
        R = hcat(-μ, -A, Matrix(1.0I, m, m))*L
        Id = Matrix(1.0I, m, m)
        @constraint(model, Symmetric([Id           -A                   Id            R;
                                      -A'          λ*Matrix(1.0I, d, d) zeros(d, m)   zeros(d, k);
                                      Id           zeros(m, d)          λ*Id          zeros(m, k);
                                      R'           zeros(k, d)          zeros(k, m)   S]) in PSDCone())
        @objective(model, Min, λ*r^2 + sum(S[i, i] for i in 1:k))
        optimize!(model)
        try
                return [value.(A) value.(μ)]
        catch
        end

        model = Model(DRO_optimizer)
        @variables(model, begin
                                μ[1:m]
                                A[1:m, 1:d]
                                empirical_error >= 0
                                coefficient_norm >= 0
                          end)
        residuals = [sqrt(w[i])*(outputs[i][j] - μ[j] - sum(A[j, l]*inputs[i][l] for l in 1:d)) for i in eachindex(w) for j in 1:m]
        @constraint(model, [empirical_error; residuals] in SecondOrderCone())
        @constraint(model, [coefficient_norm; vec(A); ones(m)] in SecondOrderCone())
        @objective(model, Min, empirical_error + r*coefficient_norm)
        optimize!(model)

        return [value.(A) value.(μ)]
end
