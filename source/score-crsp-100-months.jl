using Serialization, Printf, Dates, Statistics
include("crsp-portfolio-functions.jl")

# Scores the runs of train-and-test-crsp-100-months.jl with returns over periods of h months, in
# temp/crsp-100-months/h-month-returns. For every pool, share of the pool, setting, WPF method,
# tuning length, tuning rule and test period, a score is 100 × the mean-CVaR cost of the realised
# losses over the test period ÷ that of SAA. Each row has the mean score over the seeds and the
# number of seeds below SAA. Rows with the rule hindsight are the best fixed penalty over the test
# period, a ceiling on what tuning can reach. Run it from the repository root with
#       julia --threads=n source/score-crsp-100-months.jl h
# where h is 1 if left out.



# Tuning lengths in years and tuning rules as the number of best penalties whose portfolios are
# averaged. Each decision is tuned on the realised losses of the decisions of the years before it.
const tuning_years = [1, 2, 3]
const tuning_rules = [1, 5]
const wpf_methods = ["WPF11", "WPF22"]

# Scores of one run and setting for every method, tuning length, rule and test period.
function run_scores(run, setting)

        ρ, α = setting
        tested = (run.decisions[1] + div(12 * maximum(tuning_years), h)):run.decisions[end]
        tested_in = Dict(period => [t for t in tested if period[1] <= year(run.dates[t]) <= period[2]] for period in periods)
        saa = run.L[setting]["SAA"][:, 1]
        scores = Dict{Tuple, Float64}()
        for method in wpf_methods

                # Realised losses of each tuning length and rule. At each tested decision the penalties
                # are ranked by their cost over the tuning window, and the rule averages the portfolios
                # of the best few, whose loss is the mean of their losses.
                L = run.L[setting][method]
                K = size(L, 2)
                chosen = Dict((years, rule) => fill(NaN, size(L, 1)) for years in tuning_years for rule in tuning_rules)
                for t in tested, years in tuning_years
                        order = sortperm([pooled_cost(view(L, (t - div(12 * years, h)):(t - 1), k), ρ, α) for k in 1:K])
                        for rule in tuning_rules; chosen[(years, rule)][t] = mean(L[t, order[1:rule]]); end
                end
                for period in periods
                        t = tested_in[period]
                        saa_cost = pooled_cost(saa[t], ρ, α)
                        for ((years, rule), losses) in chosen; scores[(method, "$(period[1])-$(period[2])", string(years), rule == 1 ? "best" : "best $rule")] = 100 * pooled_cost(losses[t], ρ, α) / saa_cost; end
                        scores[(method, "$(period[1])-$(period[2])", "-", "hindsight")] = minimum(100 * pooled_cost(L[t, k], ρ, α) / saa_cost for k in 1:K)
                end

        end

        return scores
end



# Test periods as the first and last years of their decisions, the whole span and three parts of it.
# Every tuning length is tested on the same decisions, from the first with 3 years of decisions before
# it, which starts in May 2011 with monthly returns and in January 2008 with longer periods.
const h = isempty(ARGS) ? 1 : parse(Int, ARGS[1])
periods = h == 1 ? [(2011, 2026), (2011, 2016), (2017, 2021), (2022, 2026)] : [(2008, 2026), (2008, 2013), (2014, 2019), (2020, 2026)]

# Runs grouped by pool and share of the pool.
folder = "temp/crsp-100-months/$h-month-returns"
files = filter(endswith(".jls"), readdir(folder; join = true))
runs = [deserialize(file) for file in files]
run_groups = sort(unique([(run.pool, run.fraction) for run in runs]); by = group -> (group[1], -group[2]))
settings_run = sort(collect(keys(runs[1].L)))

# Scores of every run and setting, in parallel.
pairs = [(i, setting) for i in eachindex(runs) for setting in settings_run]
results = Vector{Dict{Tuple, Float64}}(undef, length(pairs))
Threads.@threads :greedy for p in eachindex(pairs); results[p] = run_scores(runs[pairs[p][1]], pairs[p][2]); end

# Mean over the seeds and the number below SAA, one row per group, setting and key.
open("$folder/scores.csv", "w") do io
        println(io, "pool,fraction,rho,alpha,method,period,tuning,rule,score,below,seeds")
        for (pool, fraction) in run_groups, setting in settings_run
                rows = [results[p] for p in eachindex(pairs) if pairs[p][2] == setting && (runs[pairs[p][1]].pool, runs[pairs[p][1]].fraction) == (pool, fraction)]
                for key in sort(collect(keys(rows[1])))
                        values = [row[key] for row in rows]
                        @printf(io, "%s,%.2f,%.1f,%.1f,%s,%s,%s,%s,%.2f,%d,%d\n", pool, fraction, setting..., key..., mean(values), count(<(100), values), length(values))
                end

        end
end
@printf("wrote %s/scores.csv from %d runs\n", folder, length(runs))
