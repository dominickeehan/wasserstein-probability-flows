const DEBUG = Ref(false)
using LinearAlgebra

# Faster WPF solves and DLBA prices for every-product-fast.jl, with the same problems and answers as
# every-product.jl.
#
# The optimal WPF flows use only about one pair of weeks in a hundred, mostly each week with the next
# week of the same price. column_WPF solves the problem of interior_point_WPF on a few pairs, checks the
# reduced cost λ D[i, j] - y[j] + y[T + i] of every other pair and adds those below zero (up to a small
# margin) until none is left. The restricted problem has the same optimum once no pair is added. Its
# Schur complement is sparse and has a sparse LDLᵀ factor in the natural order of the weeks, which
# ldl_numeric! finds in a few microseconds. The weights agree with interior_point_WPF to about 1e-10,
# except where the optimum has several terminal weights: then both are optimal and the dense method
# takes the centre of them.



# Interior-point method of interior_point_WPF on the pairs I[k] < J[k] only. D is the full distance matrix,
# for the same cost scale. Returns s, e, the flows G of the pairs, x and the duals y.
function sparse_interior_point_WPF(D, λ, n_obs, I, J; tolerance = 1e-10, ρ = 1e-10, maximum_iterations = 200)

        T = size(D, 1)
        m = 2T + 1
        P = length(I)
        n = 2T + P
        d = [D[I[k], J[k]] for k in 1:P]
        cost_scale = maximum(n_obs) + λ * maximum(D)
        into, out = [Int[] for t in 1:T], [Int[] for t in 1:T]
        for k in 1:P; push!(into[J[k]], k); push!(out[I[k]], k); end

        # Upper triangle of S in compressed columns (colptr, rowval, nzval): the clique of every in-node j (j
        # and the first weeks of its pairs), then the diagonal, the last column and the corner. Members 1:T of
        # a clique are the weeks themselves and T + k the pairs. Entry c of these lists adds to nzval[at[c]].
        week(u) = u <= T ? u : I[u - T]
        clique_j, clique_a, clique_b, row, col = Int[], Int[], Int[], Int[], Int[]
        for j in 1:T

                members = [j; [T + k for k in into[j]]]
                for a in eachindex(members), b in a:length(members)
                        u, v = week(members[a]), week(members[b])
                        push!(clique_j, j); push!(clique_a, members[a]); push!(clique_b, members[b])
                        push!(row, min(u, v)); push!(col, max(u, v))
                end

        end
        append!(row, 1:T, 1:T, T + 1); append!(col, 1:T, fill(T + 1, T), T + 1)
        key = [(col[c] - 1) * (T + 1) + row[c] for c in eachindex(row)]
        at, rowval, colptr = zeros(Int, length(key)), Int[], zeros(Int, T + 2)
        last_key = 0
        for c in sortperm(key)
                if key[c] != last_key; push!(rowval, row[c]); colptr[col[c] + 1] += 1; last_key = key[c]; end
                at[c] = length(rowval)
        end
        colptr[1] = 1; for k in 1:(T + 1); colptr[k + 1] += colptr[k]; end
        nzval = zeros(length(rowval))
        cliques = length(clique_j)
        clique_at, diagonal_at, last_at, corner_at = at[1:cliques], at[cliques .+ (1:T)], at[(cliques + T) .+ (1:T)], at[end]

        # Structure of the LDLᵀ factor and its workspace.
        Lp, parent = ldl_symbolic(colptr, rowval)
        Li, Lx, D_ldl = zeros(Int, Lp[end] - 1), zeros(Lp[end] - 1), zeros(T + 1)
        Lnz, Y, pattern, flag = zeros(Int, T + 1), zeros(T + 1), zeros(Int, T + 1), zeros(Int, T + 1)
        solution = zeros(T + 1)

        # Interior starting point of interior_point_WPF.
        s, e = fill(1 / T, T), fill(1 / T, T)
        G = fill(1 / T^2, P)
        x = copy(s); for k in 1:P; x[J[k]] += G[k]; end
        zs, ze = ones(T), ones(T)
        zG = [1 + λ * d[k] for k in 1:P]
        y = zeros(m)

        rx, rs, re, rG, rp = zeros(T), zeros(T), zeros(T), zeros(P), zeros(m)
        α_in, β_out, δ, h = zeros(T), zeros(T), zeros(T), zeros(P)
        member = zeros(T + P)
        u, z, Bv = zeros(T), zeros(T + 1), zeros(T)
        ws, we, wG, wx, rhs = zeros(T), zeros(T), zeros(P), zeros(T), zeros(m)
        Δs, Δe, ΔG, Δx, Δy = zeros(T), zeros(T), zeros(P), zeros(T), zeros(m)
        Δzs, Δze, ΔzG = zeros(T), zeros(T), zeros(P)
        Δs_affine, Δe_affine, Δzs_affine, Δze_affine = zeros(T), zeros(T), zeros(T), zeros(T)
        cs, ce, cG = zeros(T), zeros(T), zeros(P)
        α = 0.0
        converged = false

        # B v for values v of the out-nodes and Bᵀ w for values w of the in-nodes, with B[j, i] = -h of the
        # pair i -> j and B[t, t] = -x[t]^2 / n[t].
        B_times!(r, v) = (@inbounds for j in 1:T; r[j] = -x[j]^2 / n_obs[j] * v[j]; for k in into[j]; r[j] -= h[k] * v[I[k]]; end; end; r)
        Bᵀ_times!(r, w) = (@inbounds for i in 1:T; r[i] = -x[i]^2 / n_obs[i] * w[i]; for k in out[i]; r[i] -= h[k] * w[J[k]]; end; end; r)

        # Newton direction and step of interior_point_WPF, with the Schur complement solved by its LDLᵀ factor.
        function direction!(corrector, σμ)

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
                solution .= z
                ldl_solve!(solution, Lp, Li, Lx, D_ldl)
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
                DEBUG[] && println("it $iteration α $(round(α, sigdigits=3)) primal $(maximum(abs, rp)) dual $dual_residual gap $(n*μ) min x $(minimum(x)) min s $(minimum(s)) min e $(minimum(e))")
                if maximum(abs, rp) <= tolerance && dual_residual <= tolerance && n * μ <= tolerance; converged = true; break; end

                # Schur complement of the flow-in block,
                #       S = [diag(β_out) - Bᵀ diag(1 ./ α_in) B   -Bᵀ (δ ./ α_in); ·   corner - Σ_t δ[t]^2 / α_in[t]].
                @inbounds for t in 1:T; member[t] = -x[t]^2 / n_obs[t]; end
                @inbounds for k in 1:P; member[T + k] = -h[k]; end
                fill!(nzval, 0.0)
                @inbounds for c in eachindex(clique_at); nzval[clique_at[c]] -= member[clique_a[c]] * member[clique_b[c]] / α_in[clique_j[c]]; end
                @inbounds for t in 1:T; nzval[diagonal_at[t]] += β_out[t]; u[t] = δ[t] / α_in[t]; end
                Bᵀ_times!(Bv, u)
                @inbounds for t in 1:T; nzval[last_at[t]] = -Bv[t]; end
                nzval[corner_at] = corner - sum(δ[t]^2 / α_in[t] for t in 1:T)

                # Stop if S is not positive definite, where the Cholesky factorization of interior_point_WPF fails.
                if !ldl_numeric!(Lx, Li, D_ldl, colptr, rowval, nzval, Lp, parent, Lnz, Y, pattern, flag); DEBUG[] && println("LDL failed, D ", D_ldl[findfirst(d -> !(d > 0), D_ldl)], " at ", findfirst(d -> !(d > 0), D_ldl)); break; end

                # Predictor step towards complementarity zero, then the corrector with Mehrotra's term.
                fill!(cs, 0.0); fill!(ce, 0.0)
                α_affine = direction!(false, 0.0)
                μ_affine = sum((s[t] + α_affine * Δs[t]) * (zs[t] + α_affine * Δzs[t]) + (e[t] + α_affine * Δe[t]) * (ze[t] + α_affine * Δze[t]) for t in 1:T) +
                           sum((G[k] + α_affine * ΔG[k]) * (zG[k] + α_affine * ΔzG[k]) for k in 1:P; init = 0.0)
                σ = (μ_affine / n / μ)^3
                Δs_affine .= Δs; Δe_affine .= Δe
                Δzs_affine .= Δzs; Δze_affine .= Δze
                cs .= σ * μ .- Δs_affine .* Δzs_affine
                ce .= σ * μ .- Δe_affine .* Δze_affine
                α = min(1.0, 0.99 * direction!(true, σ * μ))

        end

        # Same retry with a hundred times the regularization as interior_point_WPF.
        if !converged && ρ < 1e-9; return sparse_interior_point_WPF(D, λ, n_obs, I, J; tolerance = tolerance, ρ = 100ρ, maximum_iterations = maximum_iterations); end
        if !converged; error("sparse WPF interior-point method stopped before convergence"); end

        return s, e, G, x, y
end

# Elimination tree and column pointers of the LDLᵀ factor of a symmetric matrix stored as its upper
# triangle in compressed columns, in the natural order (T. A. Davis, Algorithm 849: a concise sparse
# Cholesky factorization package, ACM TOMS 31, 2005).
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

# WPF solve on the pairs that can carry flow, starting from the pairs in start. Every pair whose reduced
# cost is below θ times the cost scale is added and the problem solved again, until none is added.
# Returns e and the pairs with their flows.
function column_WPF(D, λ, n_obs, start; θ = 1e-8, tolerance = 1e-10, ρ = 1e-10)

        T = size(D, 1)
        cost_scale = maximum(n_obs) + λ * maximum(D)
        chosen = falses(T, T)
        I, J = Int[], Int[]
        for (i, j) in start; if !chosen[i, j]; chosen[i, j] = true; push!(I, i); push!(J, j); end; end
        while true

                order = sortperm(collect(zip(J, I)))
                I, J = I[order], J[order]
                s, e, G, x, y = sparse_interior_point_WPF(D, λ, n_obs, I, J; tolerance = tolerance, ρ = ρ)
                added = 0
                @inbounds for j in 2:T, i in 1:(j - 1)
                        chosen[i, j] && continue
                        if λ * D[i, j] - y[j] + y[T + i] < θ * cost_scale; chosen[i, j] = true; push!(I, i); push!(J, j); added += 1; end
                end
                if added == 0; return e, I, J, G; end

        end
end

# Pairs to start from: every week with the next week of the same price, and the newest week from the
# latest earlier week of every other price.
function start_pairs(p)

        T = length(p)
        pairs = Tuple{Int, Int}[]
        for i in 1:T; j = findnext(==(p[i]), p, i + 1); j === nothing || push!(pairs, (i, j)); end
        for z in unique(p); z == p[T] && continue; i = findlast(==(z), view(p, 1:(T - 1))); i === nothing || push!(pairs, (i, T)); end

        return pairs
end



# W2_DRO_price of refine-functions.jl without its closures, which Julia boxes because they change best,
# x, M, B and E. Same operations in the same order, so the same price to the last bit.
function W2_DRO_price_fast(v, q, ε, c)

        best, x, K = 1e-12, Inf, length(v)
        @inbounds for b in 1:K

                v[b] <= c && continue
                m = v[b] - c; M = 0.0; B = 0.0; E = ε^2
                for i in (b + 1):K; M += q[i]; end
                for k in b:-1:1

                        g = v[b] - v[k]; M += q[k]; B += q[k] * g; E -= q[k] * g^2
                        low, high = g, v[b] - max(c, k == 1 ? c : v[k - 1])
                        if low <= high && M > 0
                                for u in (low, high)
                                        z = u <= 0 ? (E <= 0 ? m * M : -Inf) : (m - u) * (M - 2B / u - E / u^2)
                                        if z > best; best, x = z, v[b] - u; end
                                end
                                P, Q = -(2B * m - E) / M, -2E * m / M; Δ = (Q / 2)^2 + (P / 3)^3
                                if Δ >= 0
                                        u = cbrt(-Q / 2 + sqrt(Δ)) + cbrt(-Q / 2 - sqrt(Δ))
                                        if low < u < high
                                                z = u <= 0 ? (E <= 0 ? m * M : -Inf) : (m - u) * (M - 2B / u - E / u^2)
                                                if z > best; best, x = z, v[b] - u; end
                                        end
                                else
                                        h = 2 * sqrt(-P / 3); θ = acos(clamp(3Q / (P * h), -1, 1)) / 3
                                        for j in 0:2
                                                u = h * cos(θ - 2π * j / 3)
                                                if low < u < high
                                                        z = u <= 0 ? (E <= 0 ? m * M : -Inf) : (m - u) * (M - 2B / u - E / u^2)
                                                        if z > best; best, x = z, v[b] - u; end
                                                end
                                        end
                                end
                        end
                        v[k] <= c && break

                end

        end

        return x, best
end
