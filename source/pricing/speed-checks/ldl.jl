# Sparse LDLᵀ of a symmetric matrix stored as its upper triangle in CSC form (T. Davis, LDL, ACM TOMS 2005),
# in the natural order.
function ldl_symbolic(n, Ap, Ai)
        Parent, Lnz, Flag = zeros(Int, n), zeros(Int, n), zeros(Int, n)
        for k in 1:n
                Parent[k] = 0; Flag[k] = k; Lnz[k] = 0
                for p in Ap[k]:(Ap[k + 1] - 1)
                        i = Ai[p]
                        if i < k
                                while Flag[i] != k
                                        if Parent[i] == 0; Parent[i] = k; end
                                        Lnz[i] += 1; Flag[i] = k; i = Parent[i]
                                end
                        end
                end
        end
        Lp = ones(Int, n + 1); for k in 1:n; Lp[k + 1] = Lp[k] + Lnz[k]; end
        return Lp, Parent
end
