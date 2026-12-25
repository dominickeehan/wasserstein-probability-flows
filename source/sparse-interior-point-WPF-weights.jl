# Wasserstein probability flow weights of interior_point_WPF in interior-point-WPF-weights.jl for a whole
# list of λ, found much faster on long histories by solving on the few pairs of observations that carry
# flow.
#
# The optimal flows use about one or two pairs per observation out of the T (T - 1) / 2 pairs.
# interior_point_WPF_on_pairs is the method of interior_point_WPF with flows on a given list of pairs only,
# so that M = A H⁻¹ Aᵀ is sparse and takes a sparse LDLᵀ factorization in place of the dense Cholesky
# factorization. interior_point_WPF_path solves on a list of pairs, finds the reduced cost
#       λ D[i, j] - y[j] + y[T + i]
# of every pair left out and adds the pairs where it is below zero (up to a small margin) until there are
# none. The flows on the list are then optimal over every pair. The weights agree with interior_point_WPF
# to about 1e-6 where the optimal weights are unique.

using LinearAlgebra, SparseArrays

include("interior-point-WPF-weights.jl")



# Elimination tree and column pointers of the LDLᵀ factor of a symmetric matrix stored as its upper
# triangle in compressed columns (T. A. Davis, Algorithm 849: a concise sparse Cholesky factorization
# package, doi:10.1145/1114268.1114277). These three functions are those of pricing/sparse-WPF.jl.
function ldl_symbolic(Ap, Ai)

        n = length(Ap) - 1
        parent, Lnz, flag = zeros(Int, n), zeros(Int, n), zeros(Int, n)
        @inbounds for k in 1:n

                flag[k] = k
                for p in Ap[k]:(Ap[k + 1] - 1)
                        i = Ai[p]
                        i < k || continue
                        while flag[i] != k
                                if parent[i] == 0; parent[i] = k; end
                                Lnz[i] += 1; flag[i] = k; i = parent[i]
                        end
                end

        end
        Lp = ones(Int, n + 1); for k in 1:n; Lp[k + 1] = Lp[k] + Lnz[k]; end

        return Lp, parent
end

# L and D of the LDLᵀ factor with the structure from ldl_symbolic, row by row as in Davis's ldl_numeric.
# Returns false if a pivot is not positive, so that the matrix is not positive definite.
function ldl_numeric!(Lx, Li, D, Ap, Ai, Ax, Lp, parent, Lnz, Y, pattern, flag)

        n = length(Ap) - 1
        @inbounds for k in 1:n

                # Pattern of row k of L in topological order, with row k of the matrix scattered into Y.
                Y[k] = 0.0; top = n + 1; flag[k] = k; Lnz[k] = 0
                for p in Ap[k]:(Ap[k + 1] - 1)
                        i = Ai[p]
                        i <= k || continue
                        Y[i] += Ax[p]
                        len = 0
                        while flag[i] != k; len += 1; pattern[len] = i; flag[i] = k; i = parent[i]; end
                        while len > 0; top -= 1; pattern[top] = pattern[len]; len -= 1; end
                end

                # Row k of L by a sparse triangular solve, and the pivot D[k].
                D[k] = Y[k]; Y[k] = 0.0
                for t in top:n
                        i = pattern[t]; yi = Y[i]; Y[i] = 0.0
                        p2 = Lp[i] + Lnz[i]
                        for p in Lp[i]:(p2 - 1); Y[Li[p]] -= Lx[p] * yi; end
                        l_ki = yi / D[i]
                        D[k] -= l_ki * yi
                        Li[p2] = k; Lx[p2] = l_ki; Lnz[i] += 1
                end
                if !(D[k] > 0); return false; end

        end

        return true
end

# Solves L D Lᵀ x = b, with b given in x.
function ldl_solve!(x, Lp, Li, Lx, D)

        n = length(D)
        @inbounds for j in 1:n; xj = x[j]; for p in Lp[j]:(Lp[j + 1] - 1); x[Li[p]] -= Lx[p] * xj; end; end
        @inbounds for j in 1:n; x[j] /= D[j]; end
        @inbounds for j in n:-1:1; xj = x[j]; for p in Lp[j]:(Lp[j + 1] - 1); xj -= Lx[p] * x[Li[p]]; end; x[j] = xj; end

        return x
end



# Optimal flows for one λ when only the pairs I[k] < J[k] can carry flow. The pairs are sorted by I and then
# J, and d holds their distances. Returns whether the method converged, s, e, the flows G of the pairs, the
# duals y and the duals zG of the flows of the pairs, which at the optimum are their reduced costs.
function interior_point_WPF_on_pairs(d, I, J, T, λ, cost_scale; tolerance = 1e-10, ρ = 1e-10, maximum_iterations = 100)

        m = 2T + 1
        P = length(I)
        n = 2T + P

        # Upper triangle of M in compressed columns. Column t has the diagonal entry of flow in to t. Column
        # T + i has the entry of x[i], the pairs out of i and the diagonal entry of flow out of i. The last
        # column has the entries of s and the corner. Pair k is entry pair_entry[k].
        first_pair = ones(Int, T + 1)
        for k in 1:P; first_pair[I[k] + 1] += 1; end
        for i in 1:T; first_pair[i + 1] += first_pair[i] - 1; end
        colptr = zeros(Int, m + 1)
        colptr[1] = 1
        for t in 1:T; colptr[t + 1] = colptr[t] + 1; end
        for i in 1:T; colptr[T + i + 1] = colptr[T + i] + 2 + first_pair[i + 1] - first_pair[i]; end
        colptr[m + 1] = colptr[m] + T + 1
        rowval, pair_entry = zeros(Int, colptr[m + 1] - 1), zeros(Int, P)
        for t in 1:T; rowval[t] = t; end
        for i in 1:T

                entry = colptr[T + i]
                rowval[entry] = i
                for k in first_pair[i]:(first_pair[i + 1] - 1); entry += 1; rowval[entry] = J[k]; pair_entry[k] = entry; end
                rowval[entry + 1] = T + i

        end
        for t in 1:T; rowval[colptr[m] + t - 1] = t; end
        rowval[end] = m

        # Order of elimination that keeps the factor sparse, from CHOLMOD on a positive definite matrix
        # with the pattern of M. Entry of M goes to entry moved[entry] of the upper triangle of
        # M[order, order], and the structure of its LDLᵀ factor follows.
        nzval = fill(-1.0, length(rowval))
        for column in 1:m; nzval[colptr[column + 1] - 1] = m; end
        order = cholesky(Symmetric(SparseMatrixCSC(m, m, colptr, rowval, nzval), :U)).p
        position = invperm(order)
        ordered_colptr, ordered_rowval, ordered_nzval, moved = ones(Int, m + 1), zeros(Int, length(rowval)), zeros(length(rowval)), zeros(Int, length(rowval))
        for column in 1:m, entry in colptr[column]:(colptr[column + 1] - 1); ordered_colptr[max(position[rowval[entry]], position[column]) + 1] += 1; end
        for column in 1:m; ordered_colptr[column + 1] += ordered_colptr[column] - 1; end
        next = ordered_colptr[1:m]
        for column in 1:m, entry in colptr[column]:(colptr[column + 1] - 1)
                low, high = minmax(position[rowval[entry]], position[column])
                moved[entry] = next[high]; ordered_rowval[next[high]] = low; next[high] += 1
        end
        Lp, parent = ldl_symbolic(ordered_colptr, ordered_rowval)
        Li, Lx, D = zeros(Int, Lp[end] - 1), zeros(Lp[end] - 1), zeros(m)
        Lnz, Y, pattern, flag, solution = zeros(Int, m), zeros(m), zeros(Int, m), zeros(Int, m), zeros(m)

        # Starting point with s and e equal and every product of a flow and its dual at least one, which
        # is the weight of each logarithm in the objective. It takes about a third of the iterations of
        # the starting point of interior_point_WPF.
        s, e = fill(1 / T, T), fill(1 / T, T)
        G = fill(1 / max(T, P), P)
        x = copy(s)
        for k in 1:P; x[J[k]] += G[k]; end
        y = zeros(m)
        for t in 1:T; y[T + t] = T; y[t] = T + 1 / x[t]; end
        y[m] = -maximum(view(y, 1:T)) - T
        zs, ze = [-y[t] - y[m] for t in 1:T], fill(Float64(T), T)
        zG = [max(λ * d[k] - y[J[k]] + y[T + I[k]], 1 / G[k]) for k in 1:P]

        rx, rs, re, rG, rp = zeros(T), zeros(T), zeros(T), zeros(P), zeros(m)
        α_in, β_out, δ, h = zeros(T), zeros(T), zeros(T), zeros(P)
        ws, we, wG, wx, rhs = zeros(T), zeros(T), zeros(P), zeros(T), zeros(m)
        Δs, Δe, ΔG, Δx, Δy = zeros(T), zeros(T), zeros(P), zeros(T), zeros(m)
        Δzs, Δze, ΔzG = zeros(T), zeros(T), zeros(P)
        Δs_affine, Δe_affine, Δzs_affine, Δze_affine = zeros(T), zeros(T), zeros(T), zeros(T)
        cs, ce, cG = zeros(T), zeros(T), zeros(P)
        α = 0.0
        converged = false

        # Newton direction and step of interior_point_WPF, with Δy from the LDLᵀ factor of M.
        function direction!(corrector, σμ)

                @inbounds for t in 1:T
                        ws[t] = (rs[t] + zs[t] - cs[t] / s[t]) * s[t] / (zs[t] + ρ * s[t])
                        we[t] = (re[t] + ze[t] - ce[t] / e[t]) * e[t] / (ze[t] + ρ * e[t])
                        wx[t] = x[t]^2 * rx[t]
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
                @inbounds for k in 1:m; solution[k] = rhs[order[k]]; end
                ldl_solve!(solution, Lp, Li, Lx, D)
                @inbounds for k in 1:m; Δy[order[k]] = solution[k]; end

                step = 1.0
                @inbounds for t in 1:T
                        Δs[t] = s[t] / (zs[t] + ρ * s[t]) * (Δy[t] + Δy[m]) - ws[t]
                        Δe[t] = e[t] / (ze[t] + ρ * e[t]) * (-Δy[T + t]) - we[t]
                        Δx[t] = x[t]^2 * (-Δy[t] + Δy[T + t] - rx[t])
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

                # Step of the last iteration and the residuals of the optimality conditions.
                s .+= α .* Δs; e .+= α .* Δe; x .+= α .* Δx
                zs .+= α .* Δzs; ze .+= α .* Δze
                y .+= α .* Δy
                @inbounds for t in 1:T
                        rx[t] = -1 / x[t] + y[t] - y[T + t]
                        rs[t] = -y[t] - y[m] - zs[t]
                        re[t] = y[T + t] - ze[t]
                        rp[t] = s[t] - x[t]
                        rp[T + t] = x[t] - e[t]
                end
                rp[m] = sum(s) - 1

                # Entries of M = A H⁻¹ Aᵀ as in interior_point_WPF, with δ[t] = s[t] / (zs[t] + ρ s[t]).
                corner = 0.0
                @inbounds for t in 1:T
                        q = s[t] / (zs[t] + ρ * s[t])
                        α_in[t] = q; δ[t] = q; corner += q
                        β_out[t] = e[t] / (ze[t] + ρ * e[t])
                        q = x[t]^2
                        α_in[t] += q; β_out[t] += q
                end

                # Step, residuals and complementarity of the pairs and their entries of M.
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

                # Stop if M is not positive definite in floating point.
                @inbounds for t in 1:T
                        nzval[t] = α_in[t]
                        nzval[colptr[T + t]] = -x[t]^2
                        nzval[colptr[T + t + 1] - 1] = β_out[t]
                        nzval[colptr[m] + t - 1] = δ[t]
                end
                @inbounds for k in 1:P; nzval[pair_entry[k]] = -h[k]; end
                nzval[end] = corner
                @inbounds for entry in eachindex(nzval); ordered_nzval[moved[entry]] = nzval[entry]; end
                if !ldl_numeric!(Lx, Li, D, ordered_colptr, ordered_rowval, ordered_nzval, Lp, parent, Lnz, Y, pattern, flag); break; end

                # Predictor step towards complementarity zero.
                fill!(cs, 0.0); fill!(ce, 0.0)
                α_affine = direction!(false, 0.0)
                μ_affine = sum((s[t] + α_affine * Δs[t]) * (zs[t] + α_affine * Δzs[t]) + (e[t] + α_affine * Δe[t]) * (ze[t] + α_affine * Δze[t]) for t in 1:T) +
                           sum((G[k] + α_affine * ΔG[k]) * (zG[k] + α_affine * ΔzG[k]) for k in 1:P; init = 0.0)
                σ = (μ_affine / n / μ)^3
                Δs_affine .= Δs; Δe_affine .= Δe
                Δzs_affine .= Δzs; Δze_affine .= Δze

                # Corrector step towards complementarity σμ with Mehrotra's second-order term.
                cs .= σ * μ .- Δs_affine .* Δzs_affine
                ce .= σ * μ .- Δe_affine .* Δze_affine
                α = min(1.0, 0.99 * direction!(true, σ * μ))

        end

        return converged, s, e, G, y, zG
end

# Flows e into the sink for every λ of a list, which interior_point_WPF gives as its second output. The
# list is solved from the largest λ down, each λ starting from the pairs of the last. A pair is added when
# its reduced cost is below near times the source's dual -y[2T + 1] and some pair left out has a reduced
# cost below θ times the cost scale. A pair is left out again for the next λ when its reduced cost is above
# far times the source's dual.
function interior_point_WPF_path(D, λs; θ = 1e-8, near = 0.01, far = 0.03, tolerance = 1e-10, ρ = 1e-10)

        T = size(D, 1)
        largest_distance = maximum(D)
        flows = [zeros(T) for λ in λs]

        # Start from each observation with the next.
        I, J = collect(1:(T - 1)), collect(2:T)
        listed = falses(T, T)
        for t in 1:(T - 1); listed[t, t + 1] = true; end
        lowest_in, lowest_out, from, to = zeros(T), zeros(T), zeros(Int, T), zeros(Int, T)
        for index in sortperm(λs; rev = true)

                λ = λs[index]
                cost_scale = 1 + λ * largest_distance
                while true

                        order = sortperm((I .- 1) .* T .+ J)
                        I, J = I[order], J[order]
                        d = [D[I[k], J[k]] for k in eachindex(I)]

                        # If the method fails solve again with a regularization a hundred times larger as
                        # interior_point_WPF does, and then on every pair.
                        converged, s, e, G, y, zG = interior_point_WPF_on_pairs(d, I, J, T, λ, cost_scale; tolerance = tolerance, ρ = ρ)
                        if !converged; converged, s, e, G, y, zG = interior_point_WPF_on_pairs(d, I, J, T, λ, cost_scale; tolerance = tolerance, ρ = 100ρ); end
                        if !converged; flows[index] = interior_point_WPF(D, λ; tolerance = tolerance, ρ = ρ)[2]; break; end

                        # Pairs left out by reduced cost. Each observation keeps its pair of lowest reduced
                        # cost into it and out of it among those below zero.
                        source_dual = -y[2T + 1]
                        below_zero, below_near = 0, 0
                        fill!(lowest_in, 0.0); fill!(lowest_out, 0.0); fill!(from, 0); fill!(to, 0)
                        @inbounds for j in 2:T, i in 1:(j - 1)
                                reduced_cost = λ * D[i, j] - y[j] + y[T + i]
                                if reduced_cost < near * source_dual && !listed[i, j]
                                        below_near += 1
                                        if reduced_cost < θ * cost_scale
                                                below_zero += 1
                                                if reduced_cost < lowest_in[j]; lowest_in[j] = reduced_cost; from[j] = i; end
                                                if reduced_cost < lowest_out[i]; lowest_out[i] = reduced_cost; to[i] = j; end
                                        end
                                end
                        end

                        # The flows are optimal over every pair once none has a reduced cost below zero. When there
                        # are more than 2T pairs of low reduced cost and none of them is negative there is no pair
                        # to add below, so the flows are optimal then too.
                        if below_zero == 0 || (below_near > 2T && all(iszero, from))
                                flows[index] = e
                                for k in eachindex(I); if zG[k] > far * source_dual; listed[I[k], J[k]] = false; end; end
                                kept = [k for k in eachindex(I) if listed[I[k], J[k]]]
                                I, J = I[kept], J[kept]
                                break
                        end

                        # Add every pair with a low reduced cost, or only the lowest of each observation when
                        # there are more than 2T of them.
                        if below_near <= 2T
                                @inbounds for j in 2:T, i in 1:(j - 1)
                                        if !listed[i, j] && λ * D[i, j] - y[j] + y[T + i] < near * source_dual; listed[i, j] = true; push!(I, i); push!(J, j); end
                                end
                        else
                                for j in 1:T; if from[j] > 0 && !listed[from[j], j]; listed[from[j], j] = true; push!(I, from[j]); push!(J, j); end; end
                                for i in 1:T; if to[i] > 0 && !listed[i, to[i]]; listed[i, to[i]] = true; push!(I, i); push!(J, to[i]); end; end
                        end

                end

        end

        return flows
end

# Flows e into the sink for one λ and every history length in lengths, which are consecutive. This is
# faster than interior_point_WPF_path when a parameter is tuned over many consecutive periods. Each
# length starts from the pairs of the last length and the pairs of low cost into its new observation,
# so most solves need no pairs added. D holds the distances of the longest history. Pairs are
# added and left out as in interior_point_WPF_path.
function interior_point_WPF_rolling(D, λ, lengths; θ = 1e-8, near = 0.01, far = 0.03, tolerance = 1e-10, ρ = 1e-10)

        longest = last(lengths)
        flows = [zeros(T) for T in lengths]

        # Start from each observation with the next.
        I, J = collect(1:(first(lengths) - 1)), collect(2:first(lengths))
        listed = falses(longest, longest)
        for t in 1:(first(lengths) - 1); listed[t, t + 1] = true; end
        largest_distance = maximum(view(D, 1:first(lengths), 1:first(lengths)))
        lowest_in, lowest_out, from, to = zeros(longest), zeros(longest), zeros(Int, longest), zeros(Int, longest)
        last_y = zeros(0)
        for (index, T) in enumerate(lengths)

                # Pairs into the new observation T within near of the cheapest at the duals of the last length.
                if index > 1
                        largest_distance = max(largest_distance, maximum(view(D, 1:(T - 1), T)))
                        cheapest = Inf
                        for i in 1:(T - 1); cheapest = min(cheapest, λ * D[i, T] + last_y[T - 1 + i]); end
                        for i in 1:(T - 1)
                                if i == T - 1 || λ * D[i, T] + last_y[T - 1 + i] < cheapest - near * last_y[end]; listed[i, T] = true; push!(I, i); push!(J, T); end
                        end
                end

                cost_scale = 1 + λ * largest_distance
                while true

                        order = sortperm((I .- 1) .* T .+ J)
                        I, J = I[order], J[order]
                        d = pair_entries(D, I, J)

                        # Same retries as interior_point_WPF_path.
                        converged, s, e, G, y, zG = interior_point_WPF_on_pairs(d, I, J, T, λ, cost_scale; tolerance = tolerance, ρ = ρ)
                        if !converged; converged, s, e, G, y, zG = interior_point_WPF_on_pairs(d, I, J, T, λ, cost_scale; tolerance = tolerance, ρ = 100ρ); end
                        if !converged; flows[index] = interior_point_WPF(D[1:T, 1:T], λ; tolerance = tolerance, ρ = ρ)[2]; last_y = y; break; end

                        # Pairs left out by reduced cost, as in interior_point_WPF_path.
                        source_dual = -y[2T + 1]
                        below_zero, below_near = 0, 0
                        fill!(lowest_in, 0.0); fill!(lowest_out, 0.0); fill!(from, 0); fill!(to, 0)
                        @inbounds for j in 2:T, i in 1:(j - 1)
                                reduced_cost = λ * D[i, j] - y[j] + y[T + i]
                                if reduced_cost < near * source_dual && !listed[i, j]
                                        below_near += 1
                                        if reduced_cost < θ * cost_scale
                                                below_zero += 1
                                                if reduced_cost < lowest_in[j]; lowest_in[j] = reduced_cost; from[j] = i; end
                                                if reduced_cost < lowest_out[i]; lowest_out[i] = reduced_cost; to[i] = j; end
                                        end
                                end
                        end
                        if below_zero == 0 || (below_near > 2T && all(iszero, from))
                                flows[index] = e
                                last_y = y
                                for k in eachindex(I); if zG[k] > far * source_dual; listed[I[k], J[k]] = false; end; end
                                kept = pair_entries(listed, I, J)
                                I, J = I[kept], J[kept]
                                break
                        end

                        # Add pairs as in interior_point_WPF_path.
                        if below_near <= 2T
                                @inbounds for j in 2:T, i in 1:(j - 1)
                                        if !listed[i, j] && λ * D[i, j] - y[j] + y[T + i] < near * source_dual; listed[i, j] = true; push!(I, i); push!(J, j); end
                                end
                        else
                                for j in 1:T; if from[j] > 0 && !listed[from[j], j]; listed[from[j], j] = true; push!(I, from[j]); push!(J, j); end; end
                                for i in 1:T; if to[i] > 0 && !listed[i, to[i]]; listed[i, to[i]] = true; push!(I, i); push!(J, to[i]); end; end
                        end

                end

        end

        return flows
end

# Entries of a matrix at the pairs (I[k], J[k]).
pair_entries(D, I, J) = [D[I[k], J[k]] for k in eachindex(I)]
