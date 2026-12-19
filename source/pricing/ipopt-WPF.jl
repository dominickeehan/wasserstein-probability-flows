using JuMP, Ipopt

# The problem of counted_WPF in counted-WPF.jl solved by Ipopt, for the rare solves where the
# interior-point method fails. Returns the weights e normalized to sum to 1, or nothing if Ipopt does
# not solve it either. The problem is
#       min - Σ_t n[t] log x[t] + λ Σ_{i<j} D[i, j] G[i, j]
# subject to s[t] + Σ_{i<t} G[i, t] = x[t], x[t] = e[t] + Σ_{j>t} G[t, j] and Σ_t s[t] = 1, with s, e
# and G nonnegative. Ipopt runs one solve at a time, as its linear solver is not assumed to be safe
# across threads.
const Ipopt_lock = ReentrantLock()
function Ipopt_counted_WPF(D, λ, n)

        T = size(D, 1)
        lock(Ipopt_lock) do

                model = Model(optimizer_with_attributes(Ipopt.Optimizer, "print_level" => 0))
                @variable(model, s[1:T] >= 0, start = 1 / T)
                @variable(model, e[1:T] >= 0, start = 1 / T)
                @variable(model, x[1:T] >= 0, start = 1 / T)
                @variable(model, G[i = 1:T, j = 1:T; i < j] >= 0, start = 0)
                for t in 1:T
                        @constraint(model, s[t] + sum(G[i, t] for i in 1:(t - 1); init = 0) == x[t])
                        @constraint(model, x[t] == e[t] + sum(G[t, j] for j in (t + 1):T; init = 0))
                end
                @constraint(model, sum(s) == 1)
                @objective(model, Min, -sum(n[t] * log(x[t]) for t in 1:T) + λ * sum(D[i, j] * G[i, j] for j in 2:T for i in 1:(j - 1)))
                optimize!(model)
                if !(termination_status(model) in (LOCALLY_SOLVED, ALMOST_LOCALLY_SOLVED)); return nothing; end
                w = max.(value.(e), 0.0)

                return w ./ sum(w)
        end
end
