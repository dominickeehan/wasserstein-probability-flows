using SparseArrays, LinearAlgebra

# Interior-point method of interior_point_WPF on a subset of the pairs i < j (edges I[k] -> J[k]). The
# Schur complement of the flow-in block is sparse, so it is factorized by CHOLMOD. Returns s, e, the flows
# G of the edges, x and the duals y. D is the full distance matrix, for the scale of the costs.
function sparse_interior_point_WPF(D, λ, n_obs, I, J; tolerance = 1e-10, ρ = 1e-10, maximum_iterations = 200)

        T = size(D, 1)
        m = 2T + 1
        P = length(I)
        n = 2T + P
        d = [D[I[k], J[k]] for k in 1:P]
        cost_scale = maximum(n_obs) + λ * maximum(D)
        into = [Int[] for t in 1:T]; out = [Int[] for t in 1:T]
        for k in 1:P; push!(into[J[k]], k); push!(out[I[k]], k); end

        # Pattern of the upper triangle of S: the clique of each in-node j (j and the sources of its
        # edges), the diagonal and the last column. Positions of every product of the cliques in nzval.
        entries = Dict{Tuple{Int, Int}, Int}()
        rows, cols = Int[], Int[]
        place(a, b) = (key = a <= b ? (a, b) : (b, a); get!(entries, key) do; push!(rows, key[1]); push!(cols, key[2]); length(rows); end)
        clique_j, clique_a, clique_b, clique_at = Int[], Int[], Int[], Int[]
        for j in 1:T

                members = [j; [T + k for k in into[j]]]
                node(u) = u <= T ? u : I[u - T]
                for a in eachindex(members), b in a:length(members)
                        push!(clique_j, j); push!(clique_a, members[a]); push!(clique_b, members[b])
                        push!(clique_at, place(node(members[a]), node(members[b])))
                end

        end
        diagonal_at = [place(t, t) for t in 1:T]
        last_at = [place(t, T + 1) for t in 1:T]
        corner_at = place(T + 1, T + 1)
        S = sparse(rows, cols, collect(1.0:length(rows)), T + 1, T + 1)
        order = round.(Int, S.nzval)
        position = zeros(Int, length(rows)); position[order] .= 1:length(rows)
        clique_at, diagonal_at, last_at, corner_at = position[clique_at], position[diagonal_at], position[last_at], position[corner_at]

        # Interior starting point.
        s, e = fill(1 / T, T), fill(1 / T, T)
        G = fill(1 / T^2, P)
        x = copy(s); for k in 1:P; x[J[k]] += G[k]; end
        zs, ze = ones(T), ones(T)
        zG = [1 + λ * d[k] for k in 1:P]
        y = zeros(m)

        rx, rs, re, rG, rp = zeros(T), zeros(T), zeros(T), zeros(P), zeros(m)
        α_in, β_out, δ, h = zeros(T), zeros(T), zeros(T), zeros(P)
        weight = zeros(T + P)
        u, z = zeros(T), zeros(T + 1)
        ws, we, wG, wx, rhs = zeros(T), zeros(T), zeros(P), zeros(T), zeros(m)
        Δs, Δe, ΔG, Δx, Δy = zeros(T), zeros(T), zeros(P), zeros(T), zeros(m)
        Δzs, Δze, ΔzG = zeros(T), zeros(T), zeros(P)
        Δs_affine, Δe_affine, Δzs_affine, Δze_affine = zeros(T), zeros(T), zeros(T), zeros(T)
        cs, ce, cG = zeros(T), zeros(T), zeros(P)
        α = 0.0
        converged = false
        F = nothing

        # B v for out-node values v and Bᵀ w for in-node values w, with B[j, i] = -h for an edge i -> j and
        # B[t, t] = -x[t]^2 / n[t].
        B_times!(r, v) = (@inbounds for j in 1:T; r[j] = -x[j]^2 / n_obs[j] * v[j]; for k in into[j]; r[j] -= h[k] * v[I[k]]; end; end; r)
        Bᵀ_times!(r, w) = (@inbounds for i in 1:T; r[i] = -x[i]^2 / n_obs[i] * w[i]; for k in out[i]; r[i] -= h[k] * w[J[k]]; end; end; r)
        Bv = zeros(T)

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
                @inbounds for k in 1:P
                        if corrector; c = σμ - ΔG[k] * ΔzG[k]; cG[k] = c; else; c = 0.0; end
                        w = (rG[k] + zG[k] - c / G[k]) * G[k] / (zG[k] + ρ * G[k])
                        wG[k] = w
                        rhs[J[k]] += w
                        rhs[T + I[k]] -= w
                end

                # Δy from the Schur complement, with the flow-in rows of Δy found last.
                @inbounds for t in 1:T; u[t] = rhs[t] / α_in[t]; end
                Bᵀ_times!(Bv, u)
                @inbounds for t in 1:T; z[t] = rhs[T + t] - Bv[t]; end
                z[T + 1] = rhs[m] - sum(δ[t] * rhs[t] / α_in[t] for t in 1:T)
                solution = F \ z
                B_times!(Bv, view(solution, 1:T))
                @inbounds for t in 1:T
                        Δy[t] = (rhs[t] - Bv[t] - δ[t] * solution[T + 1]) / α_in[t]
                        Δy[T + t] = solution[t]
                end
                Δy[m] = solution[T + 1]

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


        for iteration in 1:maximum_iterations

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

                corner = 0.0
                @inbounds for t in 1:T
                        q = s[t] / (zs[t] + ρ * s[t])
                        α_in[t] = q; δ[t] = q; corner += q
                        β_out[t] = e[t] / (ze[t] + ρ * e[t])
                        q = x[t]^2 / n_obs[t]
                        α_in[t] += q; β_out[t] += q
                end
                μ_pairs, largest_rG = 0.0, 0.0
                @inbounds for k in 1:P
                        i, j = I[k], J[k]
                        g = G[k] + α * ΔG[k]; z_pair = zG[k] + α * ΔzG[k]
                        G[k], zG[k] = g, z_pair
                        r = λ * d[k] - y[j] + y[T + i] - z_pair
                        rG[k] = r
                        largest_rG = max(largest_rG, abs(r))
                        rp[j] += g
                        rp[T + i] -= g
                        μ_pairs += g * z_pair
                        q = g / (z_pair + ρ * g)
                        h[k] = q
                        α_in[j] += q; β_out[i] += q
                end
                μ = (sum(s[t] * zs[t] + e[t] * ze[t] for t in 1:T) + μ_pairs) / n
                dual_residual = max(maximum(abs, rx), maximum(abs, rs), maximum(abs, re), largest_rG) / cost_scale
                if maximum(abs, rp) <= tolerance && dual_residual <= tolerance && n * μ <= tolerance; converged = true; break; end

                # Sparse Schur complement S = [diag(β_out) - Bᵀ diag(1 ./ α_in) B   -Bᵀ (δ ./ α_in); ·   corner - Σ δ^2 ./ α_in].
                @inbounds for t in 1:T; weight[t] = -x[t]^2 / n_obs[t]; end
                @inbounds for k in 1:P; weight[T + k] = -h[k]; end
                fill!(S.nzval, 0.0)
                @inbounds for c in eachindex(clique_at)
                        a, b = clique_a[c], clique_b[c]
                        S.nzval[clique_at[c]] -= weight[a] * weight[b] / α_in[clique_j[c]]
                end
                @inbounds for t in 1:T; S.nzval[diagonal_at[t]] += β_out[t]; u[t] = δ[t] / α_in[t]; end
                Bᵀ_times!(Bv, u)
                @inbounds for t in 1:T; S.nzval[last_at[t]] = -Bv[t]; end
                S.nzval[corner_at] = corner - sum(δ[t]^2 / α_in[t] for t in 1:T)

                F = F === nothing ? cholesky(Symmetric(S, :U); check = false) : cholesky!(F, Symmetric(S, :U); check = false)
                if !issuccess(F); break; end

                fill!(cs, 0.0); fill!(ce, 0.0)
                α_affine = direction!(F, false, 0.0)
                μ_affine = sum((s[t] + α_affine * Δs[t]) * (zs[t] + α_affine * Δzs[t]) + (e[t] + α_affine * Δe[t]) * (ze[t] + α_affine * Δze[t]) for t in 1:T) +
                           sum((G[k] + α_affine * ΔG[k]) * (zG[k] + α_affine * ΔzG[k]) for k in 1:P; init = 0.0)
                σ = (μ_affine / n / μ)^3
                Δs_affine .= Δs; Δe_affine .= Δe
                Δzs_affine .= Δzs; Δze_affine .= Δze
                cs .= σ * μ .- Δs_affine .* Δzs_affine
                ce .= σ * μ .- Δe_affine .* Δze_affine
                α = min(1.0, 0.99 * direction!(F, true, σ * μ))

        end

        if !converged && ρ < 1e-9; return sparse_interior_point_WPF(D, λ, n_obs, I, J; tolerance = tolerance, ρ = 100ρ, maximum_iterations = maximum_iterations); end
        if !converged; error("sparse WPF interior-point method stopped before convergence"); end

        return s, e, G, x, y
end

# WPF solve on the pairs that can carry flow. Starts from the pairs in `start` and adds every pair whose
# reduced cost λ D[i, j] - y[j] + y[T + i] is below θ times the cost scale, until none is. Returns s, e,
# x and the final pairs with their flows.
function column_WPF(D, λ, n_obs, start; θ = 1e-8, tolerance = 1e-10, ρ = 1e-10, maximum_iterations = 200)

        T = size(D, 1)
        cost_scale = maximum(n_obs) + λ * maximum(D)
        chosen = falses(T, T)
        I, J = Int[], Int[]
        for (i, j) in start; if !chosen[i, j]; chosen[i, j] = true; push!(I, i); push!(J, j); end; end
        rounds = 0
        while true

                rounds += 1
                order = sortperm(collect(zip(J, I)))
                I, J = I[order], J[order]
                s, e, G, x, y = sparse_interior_point_WPF(D, λ, n_obs, I, J; tolerance = tolerance, ρ = ρ, maximum_iterations = maximum_iterations)
                added = 0
                @inbounds for j in 2:T, i in 1:(j - 1)
                        chosen[i, j] && continue
                        if λ * D[i, j] - y[j] + y[T + i] < θ * cost_scale; chosen[i, j] = true; push!(I, i); push!(J, j); added += 1; end
                end
                if added == 0; return s, e, x, I, J, G, rounds; end

        end
end
