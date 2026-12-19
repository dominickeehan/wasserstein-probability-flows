# interior_point_WPF for observations with counts. A run of equal consecutive prices is one
# observation with count n, which turns its terms into -n log x. This is exact for the W1 penalty,
# where weight moves between equal prices at no cost and the timing of a move does not matter.

include("../interior-point-WPF-weights.jl")

# Optimal flows for one λ, from the solver with counts in interior-point-WPF-weights.jl.
counted_WPF(D, λ, n_obs; tolerance = 1e-10, ρ = 1e-10, maximum_iterations = 200) = interior_point_WPF(D, λ, n_obs; tolerance = tolerance, ρ = ρ, maximum_iterations = maximum_iterations)

# WPF11 weights on the runs of a series, for distances already divided by their median. Objective
# divided by the largest count, which leaves the weights unchanged and keeps the solve stable. Failed
# solves are counted atomically so that threads can share the count.
const failed_runs = Threads.Atomic{Int}(0)
function run_weights(D, λ, counts)

        m = maximum(counts)
        for ρ in (1e-10, 1e-7), tolerance in (1e-10, 1e-8, 1e-6)
                try
                        e = counted_WPF(D, λ / m, counts ./ m; tolerance = tolerance, ρ = ρ)[2]
                        return max.(e, 0.0) ./ sum(max.(e, 0.0))
                catch
                end
        end
        Threads.atomic_add!(failed_runs, 1)

        return counts ./ sum(counts)
end
