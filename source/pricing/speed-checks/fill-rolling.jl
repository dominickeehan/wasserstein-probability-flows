using Statistics, LinearAlgebra, Printf, SparseArrays
include("../refine-functions.jl")
include("../sparse-WPF.jl")
include("ldl.jl")
for (chain, row) in (("loblaws", 201), ("billa", 201), ("parknshop", 201), ("woolworths", 201))
        lines = readlines("data/pricing-prices/$chain.tsv")
        list = [parse.(Float64, split(split(line, '\t')[2])) for line in lines]
        W = minimum(length, list); first_week = ceil(Int, 0.25W) + 1
        p0 = list[row][(end - W + 1):end]; typical = median(p0[1:(first_week - 1)])
        last_pairs = [Tuple{Int, Int}[] for k in 1:30]
        stats = zeros(4); count = 0
        for T in (first_week - 1):(W - 1)
                p = p0[1:T]; all(==(p[1]), p) && continue
                C = [t == u ? 0.0 : (p[t] - p[u])^2 / abs(t - u) / typical^2 for t in 1:T, u in 1:T]
                start = start_pairs(p); pairs = Tuple{Int, Int}[]
                for k in 1:30
                        local Is, Js, G
                        try; e, Is, Js, G = column_WPF(C, logrange(1, 1e5, 30)[k], ones(T), [start; pairs; last_pairs[k]]); catch; pairs = Tuple{Int, Int}[]; last_pairs[k] = pairs; continue; end
                        pairs = [(Is[q], Js[q]) for q in eachindex(Is) if G[q] > 1e-9]; last_pairs[k] = pairs
                        if T == W - 1 || T % 20 == 0
                                rows, cols = Int[], Int[]
                                for j in 1:T; members = [j; Is[Js .== j]]; for a in members, b in members; a <= b && (push!(rows, a); push!(cols, b)); end; push!(rows, j); push!(cols, T + 1); end
                                push!(rows, T + 1); push!(cols, T + 1)
                                S = sparse(rows, cols, 1.0, T + 1, T + 1); S = S + 10 * (T + 1) * LinearAlgebra.I
                                Lp, Parent = ldl_symbolic(T + 1, S.colptr, S.rowval)
                                F = cholesky(Symmetric(S, :U))
                                stats .+= [length(Is), nnz(S), Lp[end] - 1, nnz(sparse(F.L)) - (T + 1)]; count += 1
                        end
                end
        end
        @printf("%s: average pairs %.0f, nnz S %.0f, natural L %.0f, CHOLMOD L %.0f\n", chain, (stats ./ count)...)
end
