using Statistics, LinearAlgebra, Printf, SparseArrays
include("../refine-functions.jl")
include("../sparse-WPF.jl")
include("ldl.jl")
for (chain, row) in (("loblaws", 201), ("parknshop", 201), ("woolworths", 201), ("billa", 201))
        lines = readlines("data/pricing-prices/$chain.tsv")
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
        W = minimum(length, list); first_week = ceil(Int, 0.25W) + 1
        p = list[row][(end - W + 1):end][1:(W - 1)]; T = W - 1; typical = median(p[1:(first_week - 1)])
        C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
        for k in (10, 25)
                e, Is, Js, G = column_WPF(C, logrange(1, 1e5, 30)[k], ones(T), start_pairs(p))
                # pattern of S as in sparse_interior_point_WPF
                rows, cols = Int[], Int[]
                for j in 1:T; members = [j; Is[Js .== j]]; for a in members, b in members; a <= b && (push!(rows, a); push!(cols, b)); end; push!(rows, j); push!(cols, T + 1); end
                push!(rows, T + 1); push!(cols, T + 1)
                S = sparse(rows, cols, 1.0, T + 1, T + 1); S = S + 10 * (T + 1) * LinearAlgebra.I
                Lp, Parent = ldl_symbolic(T + 1, S.colptr, S.rowval)
                F = cholesky(Symmetric(S, :U))
                @printf("%s T %d λ %d: pairs %d, nnz upper S %d, natural-order L %d, CHOLMOD L %d\n", chain, T, k, length(Is), nnz(S), Lp[end] - 1, nnz(sparse(F.L)) - (T + 1))
        end
end
