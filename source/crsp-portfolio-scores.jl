using Serialization, Printf, Dates, Statistics
include("crsp-portfolio-functions.jl")

# Scores one group of crsp-portfolio-sweep.jl results, a pool, frequency and share of the pool over
# all its seeds, for crsp-portfolio-report.jl. For every setting, method, test period, tuning
# length, tuning rule and parameter range, a score is 100 × the mean-CVaR cost of the realised
# losses over the test period ÷ that of SAA. Each row has the mean score over the seeds and the
# number of seeds below SAA. Rows with the rule hindsight are the best fixed parameter of the full
# grid over the test period, a ceiling on what tuning can reach. Run it from the repository root with
#       julia --threads=n source/crsp-portfolio-scores.jl index
# where index is the group's place in groups() from 0.



# Parameters a decision may use under a range, from their effective sample sizes in months. If none
# reaches the smallest size, the one of largest size is used.
function allowed_parameters(parameter_range, ess)

        if parameter_range == "full"; return collect(eachindex(ess)); end
        if parameter_range == "half grid"; return collect(1:2:length(ess)); end
        smallest = parse(Int, chop(split(parameter_range)[2]))
        allowed = findall(>=(smallest), ess)

        return isempty(allowed) ? [argmax(ess)] : allowed
end

# Scores of one run and setting for every method, test period, tuning length, rule and range.
function run_scores(run, setting, periods)

        ρ, α = setting
        decision_dates = [run.unit_dates[first(h)] for h in run.held]
        first_unit = first(run.held[1])
        tested = findall(date -> year(date) >= minimum(first.(periods)), decision_dates)
        test_units = Dict(period => reduce(vcat, [collect(run.held[d]) for d in tested if period[1] <= year(decision_dates[d]) <= period[2]]) for period in periods)
        saa = Float64.(run.L[setting]["SAA"][:, 1])
        saa_cost = Dict(period => pooled_cost(saa[test_units[period]], ρ, α) for period in periods)
        scores = Dict{Tuple, Float64}()
        for method in methods[2:end]

                L = Float64.(run.L[setting][method])
                K = size(L, 2)
                ess = run.ess[method] .* run.months_per_block

                # Realised losses of each tuning length, rule and range. At each tested decision the
                # allowed parameters are ranked by their cost over the tuning window, and the rule
                # averages the portfolios of the best few, whose loss is the mean of their losses.
                chosen = Dict((years, rule, parameter_range) => fill(NaN, size(L, 1)) for years in tuning_lengths for rule in tuning_rules for parameter_range in parameter_ranges)
                for d in tested
                        held = run.held[d]
                        for years in tuning_lengths
                                start = years == 0 ? first_unit : max(first_unit, findfirst(>=(decision_dates[d] - Year(years)), run.unit_dates))
                                past = [pooled_cost(view(L, start:(first(held) - 1), k), ρ, α) for k in 1:K]
                                for parameter_range in parameter_ranges
                                        allowed = allowed_parameters(parameter_range, ess[d, :])
                                        order = allowed[sortperm(past[allowed])]
                                        for rule in tuning_rules; chosen[(years, rule, parameter_range)][held] .= vec(mean(L[held, order[1:min(rule, end)]], dims = 2)); end
                                end
                        end

                end
                for period in periods
                        label = "$(period[1])-$(period[2])"
                        for ((years, rule, parameter_range), losses) in chosen
                                scores[(method, label, years == 0 ? "all" : string(years), rule == 1 ? "best" : "best $rule", parameter_range)] = 100 * pooled_cost(losses[test_units[period]], ρ, α) / saa_cost[period]
                        end
                        scores[(method, label, "-", "hindsight", "full")] = minimum(100 * pooled_cost(L[test_units[period], k], ρ, α) / saa_cost[period] for k in 1:K)
                end

        end

        return scores
end



pool, frequency, fraction = groups()[parse(Int, ARGS[1]) + 1]
seeds = fraction == 1 ? [0] : collect(sample_seeds[frequency])
files = filter(isfile, [results_file(pool, frequency, fraction, seed) for seed in seeds])
@printf("%s %s %.1f: %d of %d seeds have results\n", pool, frequency, fraction, length(files), length(seeds)); flush(stdout)
if isempty(files); exit(); end
runs = [deserialize(file) for file in files]
periods = test_periods(pool)

# Scores of every run and setting, in parallel.
pairs = [(i, setting) for i in eachindex(runs) for setting in settings]
results = Vector{Dict{Tuple, Float64}}(undef, length(pairs))
Threads.@threads :greedy for p in eachindex(pairs); results[p] = run_scores(runs[pairs[p][1]], pairs[p][2], periods); end

# Mean over the seeds and the number below SAA, one row per setting and key.
mkpath("temp/crsp-scores")
open(scores_file(pool, frequency, fraction), "w") do io
        println(io, "pool,frequency,fraction,rho,alpha,method,period,tuning,rule,range,score,below,seeds")
        for setting in settings
                rows = [results[p] for p in eachindex(pairs) if pairs[p][2] == setting]
                for key in sort(collect(keys(rows[1])))
                        values = [row[key] for row in rows]
                        @printf(io, "%s,%s,%.1f,%.1f,%.2f,%s,%s,%s,%s,%s,%.2f,%d,%d\n", pool, frequency, fraction, setting..., key..., mean(values), count(<(100), values), length(values))
                end

        end
end
@printf("wrote %s\n", scores_file(pool, frequency, fraction))
