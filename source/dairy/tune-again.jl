using Serialization, Printf, Statistics, CSV

# Tunes the methods of a saved run of gdt-var-tuned-order.jl again over part of their candidates, for the
# ten-data-sets-table.jl and ten-data-sets-by-years.jl scripts.
paired_t(d) = std(d) > 0 ? mean(d)/(std(d)/sqrt(length(d))) : 0.0
equal_weights(method, (form, p, value), o) = value == Inf || (method == "Smoothing" && value == 0) || (method == "Windowing" && value >= o - p) || value == (0.0, 0.0)

# Scores of every method when tuned over the candidates that keep allows, as in the script.
function tuned(run, keep, forms_kept)

        T = length(run.dates); tune_start, test_start = ceil(Int, T/4) + 1, T ÷ 2 + 1
        forms = unique(c[1] for c in run.candidates["SAA"])
        scores = Dict{Tuple{Int, String}, Vector{Float64}}()
        for L in run.lengths, method in keys(run.candidates)

                columns = [k for (k, c) in enumerate(run.candidates[method]) if keep(method, c)]
                losses, modulus, scored = run.losses[(L, method)], run.modulus[method], run.scored[(L, method)]
                scores[(L, method)] = map(test_start:T-L) do o
                        totals = vec(sum(view(losses, tune_start:o-L, columns), dims = 1))
                        totals[isnan.(modulus[o, columns])] .= Inf
                        explosive = [modulus[o, k] > 1 && !equal_weights(method, run.candidates[method][k], o) for k in columns]
                        any(isfinite, totals[.!explosive]) && (totals[explosive] .= Inf)
                        tied = findall(<=(minimum(totals)*(1 + 1e-12)), totals)
                        scored[o, columns[tied[(length(tied) + 1) ÷ 2]]]
                end

        end
        kept_forms = [k for (k, form) in enumerate(forms) if form in forms_kept]
        for L in run.lengths
                scores[(L, "GP on time")] = [run.GP_scored[L][o, kept_forms[argmin(vec(sum(view(run.GP_losses[L], tune_start:o-L, kept_forms), dims = 1)))]] for o in test_start:T-L]
                scores[(L, "No change")] = run.still[L][test_start:T-L]
        end

        return scores
end

