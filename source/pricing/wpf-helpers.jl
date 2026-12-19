using LinearAlgebra, Statistics, Dates, Random

# WPF helpers for the earlier pricing scripts, copied from crsp-portfolio-functions.jl so that the
# pricing code does not need the portfolio study.
include("../interior-point-WPF-weights.jl")

effective_size(w) = 1 / sum(abs2, w)
squared_costs(D) = [i == j ? 0.0 : D[i, j]^2 / abs(j - i) for i in axes(D, 1), j in axes(D, 2)]

# Terminal WPF weights for the cost matrix C, or uniform weights counted as a failure if every
# tolerance fails.
const failed_weights = Threads.Atomic{Int}(0)
function wpf_weights(C, λ)

        for tolerance in (1e-10, 1e-8, 1e-6)
                try
                        e = interior_point_WPF(C, λ; tolerance = tolerance)[2]
                        return max.(e, 0.0) ./ sum(max.(e, 0.0))
                catch
                end
        end
        Threads.atomic_add!(failed_weights, 1)

        return fill(1 / size(C, 1), size(C, 1))
end
