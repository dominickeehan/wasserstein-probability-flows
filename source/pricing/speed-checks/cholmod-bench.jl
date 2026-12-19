using SparseArrays, LinearAlgebra, Printf
for T in (80, 183, 329)
        # chain-like pattern: t with t-1 and with a few random far nodes, plus a dense last row
        rows, cols, vals = Int[], Int[], Float64[]
        for t in 1:T; push!(rows, t); push!(cols, t); push!(vals, 10.0); end
        for t in 2:T; push!(rows, t - 1); push!(cols, t); push!(vals, -1.0); end
        for r in 1:div(T, 10); a, b = sort(rand(1:T, 2)); a < b && (push!(rows, a); push!(cols, b); push!(vals, -0.5)); end
        for t in 1:T; push!(rows, t); push!(cols, T + 1); push!(vals, -0.1); end
        push!(rows, T + 1); push!(cols, T + 1); push!(vals, 10.0 * T)
        S = sparse(rows, cols, vals, T + 1, T + 1)
        A = Symmetric(S, :U)
        F = cholesky(A)
        z = randn(T + 1)
        n = 2000
        t0 = time_ns(); for r in 1:n; cholesky!(F, A); end; t1 = time_ns()
        for r in 1:n; F \ z; end; t2 = time_ns()
        @printf("T %d nnz %d: refactor %.1f µs, solve %.1f µs\n", T, nnz(S), (t1 - t0) / n / 1e3, (t2 - t1) / n / 1e3)
end
