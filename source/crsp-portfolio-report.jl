using Printf, Statistics
include("crsp-portfolio-functions.jl")

# Writes temp/crsp-report.md from the scores of crsp-portfolio-scores.jl in temp/crsp-scores/. It
# has the robust-win map, then for each frequency and pool the scores of every setting pooled over
# test periods, tuning lengths, tuning rules and parameter ranges, the same split by each of them,
# the hindsight ceiling and the samples. A cell is the median score (SAA = 100) with the share of
# combinations below SAA and the share where the method is best of the four. Groups without scores
# are left out, so the report also works on part of the runs. Run it from the repository root with
#       julia source/crsp-portfolio-report.jl



# Rows of every scores file, and for each pool, frequency, share and setting the score of each
# method in each combination of test period, tuning length, rule and range.
rows = []
for file in filter(endswith(".csv"), readdir("temp/crsp-scores"; join = true))
        for line in readlines(file)[2:end]
                f = split(line, ",")
                push!(rows, (pool = f[1], frequency = f[2], fraction = parse(Float64, f[3]), setting = (parse(Float64, f[4]), parse(Float64, f[5])), method = f[6], combination = (f[7], f[8], f[9], f[10]), score = parse(Float64, f[11]), below = parse(Int, f[12]), seeds = parse(Int, f[13])))
        end
end
table = Dict()
for row in rows; get!(table, (row.pool, row.frequency, row.fraction, row.setting), Dict())[(row.method, row.combination)] = row; end
compared = ["windowing", "smoothing", "WPF11", "WPF22"]
pool_names = Dict("sp500" => "S&P 500", "top1500" => "largest 1,500")
pool_name(pool) = pool_names[split(pool, "-")[1]] * " " * split(pool, "-")[2]
setting_name((ρ, α)) = @sprintf("ρ %.1f α %.2f", ρ, α)

# Median score of each method over the combinations kept by keep, with the share below SAA, the
# share where it is best of the four, and for samples the share of seed scores below SAA.
function pooled_summary(scores, keep)

        combinations = unique([key[2] for key in keys(scores) if key[2][3] != "hindsight" && keep(key[2])])
        filter!(c -> all(haskey(scores, (method, c)) for method in compared), combinations)
        result = Dict{String, Any}()
        for method in compared
                values = [scores[(method, c)].score for c in combinations]
                best = count(c -> argmin(m -> scores[(m, c)].score, compared) == method, combinations)
                seed_share = sum(scores[(method, c)].below for c in combinations) / sum(scores[(method, c)].seeds for c in combinations)
                result[method] = (median = median(values), below = mean(values .< 100), best = best / length(combinations), seed_share = seed_share)
        end

        return result
end

cell(s) = @sprintf("%.1f (%.0f%%, %.0f%%)", s.median, 100 * s.below, 100 * s.best)
header(first_columns) = "| " * join([first_columns; ["Windowing", "Smoothing", "WPF11", "WPF22"]], " | ") * " |\n|" * repeat("---|", length(first_columns) + 4)

# Whether WPF11 or WPF22 (method) wins for a frequency, universe and setting. In both epochs, on the
# whole pool and on the 90% and 80% samples, its median score over all combinations must be below
# 100 and below the medians of windowing and smoothing, and at least 75% of the combinations must be
# below SAA. On the samples, at least 75% of the seed scores must also be below SAA. Missing groups
# give missing.
function wins(frequency, universe, setting, method)

        for epoch in ("2000", "2014"), fraction in (1.0, 0.9, 0.8)
                key = ("$universe-$epoch", frequency, fraction, setting)
                if !haskey(table, key); return missing; end
                s = pooled_summary(table[key], c -> true)
                good = s[method].median < min(100, s["windowing"].median, s["smoothing"].median) && s[method].below >= 0.75
                if fraction < 1; good = good && s[method].seed_share >= 0.75; end
                if !good; return false; end
        end

        return true
end



io = IOBuffer()
println(io, "# CRSP portfolio robustness\n")
println(io, "Scores are 100 × the mean-CVaR cost of the realised losses over the test period ÷ that of SAA. A cell is the median over the combinations of test period, tuning length, tuning rule and parameter range (share of them below SAA, share where the method is best of the four). From $(length(readdir("temp/crsp-scores"))) score files of crsp-portfolio-scores.jl.\n")

# Robust-win map and the headline settings, where a method wins at a setting and a neighbouring one.
println(io, "## Robust wins\n")
println(io, "WPF11 or WPF22 marks a setting where it wins in both epochs, on the whole pool and on the 90% and 80% samples (see wins in crsp-portfolio-report.jl). n/a marks a setting with groups not yet scored.\n")
println(io, "| Frequency, universe | " * join(setting_name.(settings), " | ") * " |\n|---|" * repeat("---|", length(settings)))
headline = String[]
for frequency in frequencies, universe in ("sp500", "top1500")
        marks = String[]
        for (ρ, α) in settings
                result = [wins(frequency, universe, (ρ, α), method) for method in ("WPF11", "WPF22")]
                if any(ismissing, result); push!(marks, "n/a"); continue; end
                push!(marks, join(["WPF11", "WPF22"][result], ", "))
                for (method, won) in zip(["WPF11", "WPF22"], result)
                        neighbours = [(ρ + δρ, α2) for (δρ, α2) in ((-0.1, α), (0.1, α))]
                        α_index = findfirst(==(α), [0.05, 0.1, 0.2])
                        append!(neighbours, [(ρ, [0.05, 0.1, 0.2][i]) for i in (α_index - 1, α_index + 1) if 1 <= i <= 3])
                        neighbours = [(round(r; digits = 1), a) for (r, a) in neighbours if (round(r; digits = 1), a) in settings]
                        if won && any(n -> coalesce(wins(frequency, universe, n, method), false), neighbours); push!(headline, "$method, $frequency, $(pool_names[universe]), $(setting_name((ρ, α)))"); end
                end

        end
        println(io, "| $frequency, $(pool_names[universe]) | " * join(marks, " | ") * " |")
end
println(io, "\nHeadline wins (a win with a neighbouring setting that also wins): ", isempty(headline) ? "none." : join(headline, "; ") * ".")

# Tables of each frequency and pool.
factors = [("Test period", 1), ("Tuning length", 2), ("Tuning rule", 3), ("Parameter range", 4)]
for frequency in frequencies, pool in pools

        if !any(haskey(table, (pool, frequency, 1.0, setting)) for setting in settings); continue; end
        println(io, "\n## $frequency, $(pool_name(pool))\n")
        println(io, "### All combinations\n\n", header(["Setting"]))
        for setting in settings
                s = pooled_summary(table[(pool, frequency, 1.0, setting)], c -> true)
                println(io, "| $(setting_name(setting)) | " * join([cell(s[m]) for m in compared], " | ") * " |")
        end

        # Hindsight ceiling, the median over the test periods of the best fixed parameter.
        println(io, "\n### Hindsight best fixed parameter\n\n| Setting | Windowing | Smoothing | WPF11 | WPF22 |\n|---|---|---|---|---|")
        for setting in settings
                scores = table[(pool, frequency, 1.0, setting)]
                println(io, "| $(setting_name(setting)) | " * join([@sprintf("%.1f", median(row.score for ((m, c), row) in scores if m == method && c[3] == "hindsight")) for method in compared], " | ") * " |")
        end

        # One table for each factor, split by its levels in the order of crsp-portfolio-functions.jl with
        # the other factors pooled.
        levels_of = Dict(1 => ["$(a)-$(b)" for (a, b) in test_periods(pool)],
                         2 => [years == 0 ? "all" : string(years) for years in tuning_lengths],
                         3 => [rule == 1 ? "best" : "best $rule" for rule in tuning_rules],
                         4 => parameter_ranges)
        for (name, position) in factors
                levels = levels_of[position]
                println(io, "\n### By $(lowercase(name))\n\n", header(["Setting", name]))
                for setting in settings, level in levels
                        s = pooled_summary(table[(pool, frequency, 1.0, setting)], c -> c[position] == level)
                        println(io, "| $(setting_name(setting)) | $level | " * join([cell(s[m]) for m in compared], " | ") * " |")
                end

        end

        # Samples of the pool, scores averaged over the seeds, with the share of seed scores below SAA.
        println(io, "\n### Samples of the pool\n\nA cell is the median of the seed-averaged scores (share of combinations below SAA, share of all seed scores below SAA).\n\n", header(["Setting", "Share"]))
        for setting in settings, fraction in fractions
                if !haskey(table, (pool, frequency, fraction, setting)); continue; end
                s = pooled_summary(table[(pool, frequency, fraction, setting)], c -> true)
                println(io, "| $(setting_name(setting)) | $(round(Int, 100 * fraction))% | " * join([@sprintf("%.1f (%.0f%%, %.0f%%)", s[m].median, 100 * s[m].below, 100 * s[m].seed_share) for m in compared], " | ") * " |")
        end

end
write("temp/crsp-report.md", take!(io))
println("wrote temp/crsp-report.md")
