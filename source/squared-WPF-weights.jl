# Wasserstein probability flow weights with squared shift penalties, the Gaussian analogues of the
# Laplace-type penalty λ Σ_t W_1(P_t, P_{t+1}) of WPF_weights in weights.jl. Needs
# WPF_distance_matrix from weights.jl and interior_point_WPF from interior-point-WPF-weights.jl.
#
# A penalty of λ Σ_t W_2(P_t, P_{t+1})^2 is linear in the paths, so it reduces to the network of
# WPF_weights with a new arc cost. A penalty of λ Σ_t W_1(P_t, P_{t+1})^2 is not, and needs a jump
# variable for every pair of observations and every step between them.



# Cost of moving mass from observation i to a later observation j under λ Σ_t W_2(P_t, P_{t+1})^2.
# Between two observations the cheapest path moves at constant speed along a straight line, so it
# costs d(i, j)^2 / (j - i). Any norm works as every norm is a geodesic metric.
function W2_squared_WPF_costs(observations, WPF_norm)

        T = length(observations)
        D = WPF_distance_matrix(observations, WPF_norm)
        costs = zeros(T, T)
        for j in 2:T, i in 1:(j - 1); costs[i, j] = costs[j, i] = D[i, j]^2 / (j - i); end

        return costs
end

# Terminal weights under λ Σ_t W_2(P_t, P_{t+1})^2, with the same interface as WPF_weights.
function W2_squared_WPF_weights(observations, λ, WPF_norm)

        T = length(observations)
        if λ == Inf; return fill(1 / T, T); end
        if λ == 0; weights = zeros(T); weights[end] = 1; return weights; end

        e = interior_point_WPF(W2_squared_WPF_costs(observations, WPF_norm), λ)[2]

        return e / sum(e)
end



# Optimal flows under λ Σ_t W_1(P_t, P_{t+1})^2 by the primal-dual interior-point method of
# interior_point_WPF. The terminal distribution sits on the observations, and between two
# observations i < j a path jumps once at some step τ with i ≤ τ < j. Variables are the source and
# sink flows s[t] and e[t], the throughputs x[t], the jumps f[n] of mass from observation k[n] to
# l[n] at step τ[n], and the transport cost C[τ] of step τ. The problem is
#       min - Σ_t log x[t] + λ Σ_τ C[τ]^2
# subject to, for each observation t and step τ,
#       s[t] + Σ_{n: l[n] = t} f[n] - x[t] = 0
#       x[t] - e[t] - Σ_{n: k[n] = t} f[n] = 0
#       Σ_{n: τ[n] = τ} D[k[n], l[n]] * f[n] - C[τ] = 0
# and Σ_t s[t] = 1, with s, e and f nonnegative. Rows 1:T of the constraint matrix A are flow in,
# rows T + 1:2T are flow out, row 2T + 1 is the total and rows 2T + 1 + τ are the step costs. There
# are about T^3 / 6 jumps but only 3T rows, so the normal equations matrix M = A H⁻¹ Aᵀ stays small.
function interior_point_W1_squared_WPF(D, λ; tolerance = 1e-9, ρ = 1e-10, maximum_iterations = 200)

        T = size(D, 1)
        m = 3T
        total = 2T + 1
        k = [k for l in 2:T for k in 1:(l - 1) for τ in k:(l - 1)]
        l = [l for l in 2:T for k in 1:(l - 1) for τ in k:(l - 1)]
        τ = [τ for l in 2:T for k in 1:(l - 1) for τ in k:(l - 1)]
        d = [D[k[n], l[n]] for n in eachindex(k)]
        N = length(d)
        n_bounded = 2T + N

        # Interior starting point. Each pair of observations starts with flow 1 / T^2 spread evenly over
        # its steps.
        s, e = fill(1 / T, T), fill(1 / T, T)
        f = [1 / (T^2 * (l[n] - k[n])) for n in 1:N]
        x = copy(s)
        C = zeros(T - 1)
        @inbounds for n in 1:N; x[l[n]] += f[n]; C[τ[n]] += d[n] * f[n]; end
        zs, ze, zf = ones(T), ones(T), ones(N)
        y = zeros(m)

        rx, rs, re, rC, rf, rp = zeros(T), zeros(T), zeros(T), zeros(T - 1), zeros(N), zeros(m)
        M = zeros(m, m)
        ws, we, wx, wC, wf, rhs = zeros(T), zeros(T), zeros(T), zeros(T - 1), zeros(N), zeros(m)
        Δs, Δe, Δx, ΔC, Δf, Δy = zeros(T), zeros(T), zeros(T), zeros(T - 1), zeros(N), zeros(m)
        Δzs, Δze, Δzf = zeros(T), zeros(T), zeros(N)
        Δs_affine, Δe_affine, Δf_affine = zeros(T), zeros(T), zeros(N)
        Δzs_affine, Δze_affine, Δzf_affine = zeros(T), zeros(T), zeros(N)
        cs, ce, cf = zeros(T), zeros(T), zeros(N)
        converged = false

        # Newton direction for complementarity targets v∘z - c with c = cs, ce and cf, using the
        # factorization F of M.
        function direction!(F)

                @inbounds for t in 1:T
                        ws[t] = (rs[t] + zs[t] - cs[t] / s[t]) * s[t] / (zs[t] + ρ * s[t])
                        we[t] = (re[t] + ze[t] - ce[t] / e[t]) * e[t] / (ze[t] + ρ * e[t])
                        wx[t] = x[t]^2 * rx[t]
                end
                @inbounds for step in 1:(T - 1); wC[step] = rC[step] / (2λ); end
                @inbounds for n in 1:N; wf[n] = (rf[n] + zf[n] - cf[n] / f[n]) * f[n] / (zf[n] + ρ * f[n]); end

                @inbounds for t in 1:T
                        rhs[t] = -rp[t] + ws[t] - wx[t]
                        rhs[T + t] = -rp[T + t] - we[t] + wx[t]
                end
                rhs[total] = -rp[total] + sum(ws)
                @inbounds for step in 1:(T - 1); rhs[total + step] = -rp[total + step] - wC[step]; end
                @inbounds for n in 1:N
                        rhs[l[n]] += wf[n]
                        rhs[T + k[n]] -= wf[n]
                        rhs[total + τ[n]] += d[n] * wf[n]
                end

                Δy .= rhs
                ldiv!(F, Δy)

                @inbounds for t in 1:T
                        Δs[t] = s[t] / (zs[t] + ρ * s[t]) * (Δy[t] + Δy[total]) - ws[t]
                        Δe[t] = e[t] / (ze[t] + ρ * e[t]) * (-Δy[T + t]) - we[t]
                        Δx[t] = x[t]^2 * (-Δy[t] + Δy[T + t] - rx[t])
                        Δzs[t] = (cs[t] - s[t] * zs[t] - zs[t] * Δs[t]) / s[t]
                        Δze[t] = (ce[t] - e[t] * ze[t] - ze[t] * Δe[t]) / e[t]
                end
                @inbounds for step in 1:(T - 1); ΔC[step] = (-Δy[total + step] - rC[step]) / (2λ); end
                @inbounds for n in 1:N
                        Δf[n] = f[n] / (zf[n] + ρ * f[n]) * (Δy[l[n]] - Δy[T + k[n]] + d[n] * Δy[total + τ[n]]) - wf[n]
                        Δzf[n] = (cf[n] - f[n] * zf[n] - zf[n] * Δf[n]) / f[n]
                end
        end

        # Largest step up to 1 that keeps the flows, their duals and the throughputs nonnegative.
        function largest_step()

                α = 1.0
                @inbounds for t in 1:T
                        if Δs[t] < 0; α = min(α, -s[t] / Δs[t]); end
                        if Δe[t] < 0; α = min(α, -e[t] / Δe[t]); end
                        if Δx[t] < 0; α = min(α, -x[t] / Δx[t]); end
                        if Δzs[t] < 0; α = min(α, -zs[t] / Δzs[t]); end
                        if Δze[t] < 0; α = min(α, -ze[t] / Δze[t]); end
                end
                @inbounds for n in 1:N
                        if Δf[n] < 0; α = min(α, -f[n] / Δf[n]); end
                        if Δzf[n] < 0; α = min(α, -zf[n] / Δzf[n]); end
                end

                return α
        end

        # Average product of each flow and its dual after a step α along the current direction.
        function complementarity(α)

                total_product = 0.0
                @inbounds for t in 1:T; total_product += (s[t] + α * Δs[t]) * (zs[t] + α * Δzs[t]) + (e[t] + α * Δe[t]) * (ze[t] + α * Δze[t]); end
                @inbounds for n in 1:N; total_product += (f[n] + α * Δf[n]) * (zf[n] + α * Δzf[n]); end

                return total_product / n_bounded
        end


        for iteration in 1:maximum_iterations

                # Residuals of the optimality conditions.
                @inbounds for t in 1:T
                        rx[t] = -1 / x[t] + y[t] - y[T + t]
                        rs[t] = -y[t] - y[total] - zs[t]
                        re[t] = y[T + t] - ze[t]
                        rp[t] = s[t] - x[t]
                        rp[T + t] = x[t] - e[t]
                end
                rp[total] = sum(s) - 1
                @inbounds for step in 1:(T - 1)
                        rC[step] = 2λ * C[step] + y[total + step]
                        rp[total + step] = -C[step]
                end
                @inbounds for n in 1:N
                        rf[n] = -y[l[n]] + y[T + k[n]] - d[n] * y[total + τ[n]] - zf[n]
                        rp[l[n]] += f[n]
                        rp[T + k[n]] -= f[n]
                        rp[total + τ[n]] += d[n] * f[n]
                end
                μ = complementarity(0.0)
                price_scale = 1 + maximum(D) * maximum(abs, view(y, (total + 1):m); init = 0.0)
                dual_residual = max(maximum(abs, rx), maximum(abs, rs), maximum(abs, re), maximum(abs, rC; init = 0.0), maximum(abs, rf)) / price_scale
                if maximum(abs, rp) <= tolerance && dual_residual <= tolerance && n_bounded * μ <= tolerance; converged = true; break; end

                # Normal equations matrix M = A H⁻¹ Aᵀ.
                fill!(M, 0.0)
                @inbounds for t in 1:T
                        h = s[t] / (zs[t] + ρ * s[t])
                        M[t, t] += h; M[t, total] += h; M[total, t] += h; M[total, total] += h
                        M[T + t, T + t] += e[t] / (ze[t] + ρ * e[t])
                        q = x[t]^2
                        M[t, t] += q; M[T + t, T + t] += q; M[t, T + t] -= q; M[T + t, t] -= q
                end
                @inbounds for step in 1:(T - 1); M[total + step, total + step] += 1 / (2λ); end
                @inbounds for n in 1:N
                        h = f[n] / (zf[n] + ρ * f[n])
                        into, out_of, cost = l[n], T + k[n], total + τ[n]
                        M[into, into] += h; M[out_of, out_of] += h; M[cost, cost] += d[n]^2 * h
                        M[into, out_of] -= h; M[out_of, into] -= h
                        M[into, cost] += d[n] * h; M[cost, into] += d[n] * h
                        M[out_of, cost] -= d[n] * h; M[cost, out_of] -= d[n] * h
                end

                # Stop if M cannot be factorized, which the regularization ρ prevents in almost every solve.
                F = cholesky!(Symmetric(M); check = false)
                if !issuccess(F); break; end

                # Predictor step towards complementarity zero.
                fill!(cs, 0.0); fill!(ce, 0.0); fill!(cf, 0.0)
                direction!(F)
                α_affine = largest_step()
                σ = (complementarity(α_affine) / μ)^3
                Δs_affine .= Δs; Δe_affine .= Δe; Δf_affine .= Δf
                Δzs_affine .= Δzs; Δze_affine .= Δze; Δzf_affine .= Δzf

                # Corrector step towards complementarity σμ with Mehrotra's second-order term.
                cs .= σ * μ .- Δs_affine .* Δzs_affine
                ce .= σ * μ .- Δe_affine .* Δze_affine
                cf .= σ * μ .- Δf_affine .* Δzf_affine
                direction!(F)
                α = min(1.0, 0.99 * largest_step())

                s .+= α .* Δs; e .+= α .* Δe; x .+= α .* Δx; C .+= α .* ΔC; f .+= α .* Δf
                zs .+= α .* Δzs; ze .+= α .* Δze; zf .+= α .* Δzf
                y .+= α .* Δy

        end

        # Solve again with a regularization a hundred times larger if M fails to factorize near the
        # optimum, as in interior_point_WPF.
        if !converged && ρ < 1e-7; return interior_point_W1_squared_WPF(D, λ; tolerance = tolerance, ρ = 100ρ, maximum_iterations = maximum_iterations); end
        if !converged; error("W1 squared WPF interior-point method stopped before convergence"); end

        return s, e, f, x, C, (k, l, τ)
end

# Terminal weights under λ Σ_t W_1(P_t, P_{t+1})^2, with the same interface as WPF_weights.
function W1_squared_WPF_weights(observations, λ, WPF_norm)

        T = length(observations)
        if λ == Inf; return fill(1 / T, T); end
        if λ == 0; weights = zeros(T); weights[end] = 1; return weights; end

        e = interior_point_W1_squared_WPF(WPF_distance_matrix(observations, WPF_norm), λ)[2]

        return e / sum(e)
end
