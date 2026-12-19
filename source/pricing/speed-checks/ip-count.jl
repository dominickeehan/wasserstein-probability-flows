# Wasserstein probability flow weights of WPF_weights in weights.jl found by a primal-dual
# interior-point method on its reduced network, without a conic solver or licence. Needs
# WPF_distance_matrix from weights.jl.
#
# Variables are the flows s[t] from the source into observation t, e[t] from observation t to the
# sink and G[i, j] from observation i to a later observation j, and the throughputs x[t] (p_diag in
# weights.jl). An observation with count n[t] (one by default) stands for n[t] equal observations
# (see counted-WPF.jl). The problem is
#       min - Σ_t n[t] log x[t] + λ Σ_{i<j} D[i, j] * G[i, j]
# subject to, for each observation t,
#       s[t] + Σ_{i<t} G[i, t] - x[t] = 0
#       x[t] - e[t] - Σ_{j>t} G[t, j] = 0
# and Σ_t s[t] = 1, with s, e and G nonnegative. Rows 1:T of the constraint matrix A are flow in,
# rows T + 1:2T are flow out and row 2T + 1 is the total. Keeping x as a variable makes the Hessian
# H diagonal, so each Newton step solves normal equations with M = A H⁻¹ Aᵀ, a dense
# (2T + 1) × (2T + 1) matrix built from the network structure. Its flow-in block is diagonal, so
# only the (T + 1) × (T + 1) Schur complement of that block is factorized. Mehrotra's
# predictor-corrector method (doi:10.1137/0802028) reuses one factorization for both of its steps. A
# primal regularization ρ caps each flow's entry of H⁻¹ at 1/ρ, which keeps M factorizable near the
# optimum.

using LinearAlgebra
using LinearAlgebra: BlasInt, libblastrampoline
using LinearAlgebra.BLAS: @blasfunc

# Small dense factorizations are fastest on one BLAS thread, and the scripts already solve in
# parallel threads.
BLAS.set_num_threads(1)



# U Uᵀ for an upper triangular U, written over the upper triangle of U (LAPACK dlauum).
function lauum!(U)

        info = Ref{BlasInt}()
        ccall((@blasfunc(dlauum_), libblastrampoline), Cvoid, (Ref{UInt8}, Ref{BlasInt}, Ptr{Float64}, Ref{BlasInt}, Ptr{BlasInt}, Clong), 'U', size(U, 1), U, max(1, stride(U, 2)), info, 1)

        return U
end

# Optimal flows for one λ. Stops once the flow and optimality residuals and the duality gap are all
# below tolerance. The flows of the pairs i < j are stored in one vector, in the order of j and then i.
function interior_point_WPF(D, λ, n_obs = ones(size(D, 1)); tolerance = 1e-10, ρ = 1e-10, maximum_iterations = 200)

        T = size(D, 1)
        m = 2T + 1
        P = div(T * (T - 1), 2)
        n = 2T + P
        I, J = zeros(Int, P), zeros(Int, P)
        k = 0
        for j in 2:T, i in 1:(j - 1); k += 1; I[k] = i; J[k] = j; end
        d = [D[I[k], J[k]] for k in 1:P]
        cost_scale = maximum(n_obs) + λ * maximum(D)

        # Interior starting point.
        s, e, flows = fill(1 / T, T), fill(1 / T, T), zeros(T, T)
        for k in 1:P; flows[I[k], J[k]] = 1 / T^2; end
        x = s .+ vec(sum(flows, dims = 1))
        G = fill(1 / T^2, P)
        zs, ze = ones(T), ones(T)
        zG = [1 + λ * d[k] for k in 1:P]
        y = zeros(m)

        rx, rs, re, rG, rp = zeros(T), zeros(T), zeros(T), zeros(P), zeros(m)
        α_in, β_out, δ, h = zeros(T), zeros(T), zeros(T), zeros(P)
        S, K, KKᵀ = zeros(T + 1, T + 1), zeros(T, T), zeros(T, T)
        root, root_rhs, back, z = zeros(T), zeros(T), zeros(T), zeros(T + 1)
        ws, we, wG, wx, rhs = zeros(T), zeros(T), zeros(P), zeros(T), zeros(m)
        Δs, Δe, ΔG, Δx, Δy = zeros(T), zeros(T), zeros(P), zeros(T), zeros(m)
        Δzs, Δze, ΔzG = zeros(T), zeros(T), zeros(P)
        Δs_affine, Δe_affine, Δzs_affine, Δze_affine = zeros(T), zeros(T), zeros(T), zeros(T)
        cs, ce, cG = zeros(T), zeros(T), zeros(P)
        α = 0.0
        converged = false

        # Newton direction for complementarity targets v∘z - c, using the factorization F of S, and the
        # largest step up to 1 that keeps the flows, their duals and the throughputs nonnegative. The
        # predictor has targets c = 0. The corrector has c = σμ less the products of the predictor
        # direction, which are only found here for the pairs.
        function direction!(F, corrector, σμ)

                @inbounds for t in 1:T
                        ws[t] = (rs[t] + zs[t] - cs[t] / s[t]) * s[t] / (zs[t] + ρ * s[t])
                        we[t] = (re[t] + ze[t] - ce[t] / e[t]) * e[t] / (ze[t] + ρ * e[t])
                        wx[t] = x[t]^2 / n_obs[t] * rx[t]
                end
                @inbounds for t in 1:T
                        rhs[t] = -rp[t] + ws[t] - wx[t]
                        rhs[T + t] = -rp[T + t] - we[t] + wx[t]
                end
                rhs[m] = -rp[m] + sum(ws)
                local k = 0
                @inbounds for j in 2:T

                        into = rhs[j]
                        for i in 1:(j - 1)
                                k += 1
                                if corrector; c = σμ - ΔG[k] * ΔzG[k]; cG[k] = c; else; c = 0.0; end
                                w = (rG[k] + zG[k] - c / G[k]) * G[k] / (zG[k] + ρ * G[k])
                                wG[k] = w
                                into += w
                                rhs[T + i] -= w
                        end
                        rhs[j] = into

                end

                # Δy from the Schur complement, with the flow-in rows of Δy found last.
                @inbounds for t in 1:T; root_rhs[t] = rhs[t] / root[t]; end
                mul!(view(z, 1:T), UpperTriangular(K), root_rhs)
                @inbounds for t in 1:T; z[t] = rhs[T + t] - z[t]; end
                z[T + 1] = rhs[m] - sum(δ[t] * rhs[t] / α_in[t] for t in 1:T)
                ldiv!(F, z)
                mul!(back, UpperTriangular(K)', view(z, 1:T))
                @inbounds for t in 1:T
                        Δy[t] = (rhs[t] - root[t] * back[t] - δ[t] * z[T + 1]) / α_in[t]
                        Δy[T + t] = z[t]
                end
                Δy[m] = z[T + 1]

                step = 1.0
                @inbounds for t in 1:T
                        Δs[t] = s[t] / (zs[t] + ρ * s[t]) * (Δy[t] + Δy[m]) - ws[t]
                        Δe[t] = e[t] / (ze[t] + ρ * e[t]) * (-Δy[T + t]) - we[t]
                        Δx[t] = x[t]^2 / n_obs[t] * (-Δy[t] + Δy[T + t] - rx[t])
                        Δzs[t] = (cs[t] - s[t] * zs[t] - zs[t] * Δs[t]) / s[t]
                        Δze[t] = (ce[t] - e[t] * ze[t] - ze[t] * Δe[t]) / e[t]
                        if Δs[t] < 0; step = min(step, -s[t] / Δs[t]); end
                        if Δe[t] < 0; step = min(step, -e[t] / Δe[t]); end
                        if Δx[t] < 0; step = min(step, -x[t] / Δx[t]); end
                        if Δzs[t] < 0; step = min(step, -zs[t] / Δzs[t]); end
                        if Δze[t] < 0; step = min(step, -ze[t] / Δze[t]); end
                end
                @inbounds for k in 1:P
                        c = corrector ? cG[k] : 0.0
                        δG = h[k] * (Δy[J[k]] - Δy[T + I[k]]) - wG[k]
                        δzG = (c - G[k] * zG[k] - zG[k] * δG) / G[k]
                        ΔG[k], ΔzG[k] = δG, δzG
                        if δG < 0; step = min(step, -G[k] / δG); end
                        if δzG < 0; step = min(step, -zG[k] / δzG); end
                end

                return step
        end


        for iteration in 1:maximum_iterations; ITER[] += 1

                # Step of the last iteration and the residuals of the optimality conditions.
                s .+= α .* Δs; e .+= α .* Δe; x .+= α .* Δx
                zs .+= α .* Δzs; ze .+= α .* Δze
                y .+= α .* Δy
                @inbounds for t in 1:T
                        rx[t] = -n_obs[t] / x[t] + y[t] - y[T + t]
                        rs[t] = -y[t] - y[m] - zs[t]
                        re[t] = y[T + t] - ze[t]
                        rp[t] = s[t] - x[t]
                        rp[T + t] = x[t] - e[t]
                end
                rp[m] = sum(s) - 1

                # In the order flow in, flow out and total, M = A H⁻¹ Aᵀ is
                #       [diag(α_in)  B  δ; Bᵀ  diag(β_out)  0; δᵀ  0  corner]
                # with B[j, i] = -G[i, j] / (zG[i, j] + ρ G[i, j]) for i < j, B[t, t] = -x[t]^2 / n[t] and
                # δ[t] = s[t] / (zs[t] + ρ s[t]).
                corner = 0.0
                @inbounds for t in 1:T
                        q = s[t] / (zs[t] + ρ * s[t])
                        α_in[t] = q; δ[t] = q; corner += q
                        β_out[t] = e[t] / (ze[t] + ρ * e[t])
                        q = x[t]^2 / n_obs[t]
                        α_in[t] += q; β_out[t] += q
                end

                # Step, residuals and complementarity of the pairs and their entries of M.
                μ_pairs, largest_rG = 0.0, 0.0
                k = 0
                @inbounds for j in 2:T

                        into, in_flow = rp[j], α_in[j]
                        for i in 1:(j - 1)
                                k += 1
                                g = G[k] + α * ΔG[k]; z_pair = zG[k] + α * ΔzG[k]
                                G[k], zG[k] = g, z_pair
                                r = λ * d[k] - y[j] + y[T + i] - z_pair
                                rG[k] = r
                                largest_rG = max(largest_rG, abs(r))
                                into += g
                                rp[T + i] -= g
                                μ_pairs += g * z_pair
                                q = g / (z_pair + ρ * g)
                                h[k] = q
                                in_flow += q; β_out[i] += q
                        end
                        rp[j], α_in[j] = into, in_flow

                end
                μ = (sum(s[t] * zs[t] + e[t] * ze[t] for t in 1:T) + μ_pairs) / n
                dual_residual = max(maximum(abs, rx), maximum(abs, rs), maximum(abs, re), largest_rG) / cost_scale
                if maximum(abs, rp) <= tolerance && dual_residual <= tolerance && n * μ <= tolerance; converged = true; break; end

                # Schur complement of the flow-in block
                #       S = [diag(β_out) - K Kᵀ   -K δ ./ root; ·   corner - Σ_t δ[t]^2 / α_in[t]]
                # with root = sqrt.(α_in) and K = Bᵀ diag(1 ./ root), which is upper triangular.
                root .= sqrt.(α_in)
                fill!(K, 0.0)
                @inbounds for t in 1:T; K[t, t] = -(x[t]^2 / n_obs[t]) / root[t]; end
                @inbounds for k in 1:P; K[I[k], J[k]] = -h[k] / root[J[k]]; end
                root_rhs .= δ ./ root
                mul!(view(z, 1:T), UpperTriangular(K), root_rhs)
                KKᵀ .= K
                lauum!(KKᵀ)
                @inbounds for b in 1:T, a in 1:b; S[a, b] = -KKᵀ[a, b]; end
                @inbounds for t in 1:T; S[t, t] += β_out[t]; end
                @inbounds for t in 1:T; S[t, T + 1] = -z[t]; end
                S[T + 1, T + 1] = corner - sum(δ[t]^2 / α_in[t] for t in 1:T)

                # Stop if S cannot be factorized, which the regularization ρ prevents in almost every solve.
                F = cholesky!(Symmetric(S); check = false)
                if !issuccess(F); break; end

                # Predictor step towards complementarity zero.
                fill!(cs, 0.0); fill!(ce, 0.0)
                α_affine = direction!(F, false, 0.0)
                μ_affine = sum((s[t] + α_affine * Δs[t]) * (zs[t] + α_affine * Δzs[t]) + (e[t] + α_affine * Δe[t]) * (ze[t] + α_affine * Δze[t]) for t in 1:T) +
                           sum((G[k] + α_affine * ΔG[k]) * (zG[k] + α_affine * ΔzG[k]) for k in 1:P)
                σ = (μ_affine / n / μ)^3
                Δs_affine .= Δs; Δe_affine .= Δe
                Δzs_affine .= Δzs; Δze_affine .= Δze

                # Corrector step towards complementarity σμ with Mehrotra's second-order term.
                cs .= σ * μ .- Δs_affine .* Δzs_affine
                ce .= σ * μ .- Δe_affine .* Δze_affine
                α = min(1.0, 0.99 * direction!(F, true, σ * μ))

        end

        # S can still fail to factorize near the optimum in rare solves. Solve again with a regularization a
        # hundred times larger if so. The regularization changes the steps and not the optimum.
        if !converged && ρ < 1e-9; return interior_point_WPF(D, λ, n_obs; tolerance = tolerance, ρ = 100ρ, maximum_iterations = maximum_iterations); end
        if !converged; error("WPF interior-point method stopped before convergence"); end

        # Flows between observations as a T × T matrix.
        fill!(flows, 0.0)
        for k in 1:P; flows[I[k], J[k]] = G[k]; end

        return s, e, flows, x
end

# Terminal weights for one λ, with the same interface as WPF_weights.
function interior_point_WPF_weights(observations, λ, WPF_norm; distances = nothing)

        T = length(observations)
        if λ == Inf; return fill(1 / T, T); end
        if λ == 0; weights = zeros(T); weights[end] = 1; return weights; end

        D = isnothing(distances) ? WPF_distance_matrix(observations, WPF_norm) : distances
        e = interior_point_WPF(D, λ)[2]

        return e / sum(e)
end
