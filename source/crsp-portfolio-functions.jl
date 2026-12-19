using LinearAlgebra, Statistics, Dates, Random

# Settings, jobs and functions shared by crsp-portfolio-sweep.jl, crsp-portfolio-scores.jl and
# crsp-portfolio-report.jl, the robustness study of the mean-CVaR portfolio on the CRSP pools (see
# temp/portfolio-data/HPC-DESIGN.md).
include("interior-point-WPF-weights.jl")



# Pools of stocks chosen at their formation date, in temp/crsp/ (see export-crsp-pools.jl).
const pools = ["sp500-2014", "top1500-2014", "sp500-2000", "top1500-2000"]
const frequencies = ["monthly", "weekly", "daily"]

# Shares of the pool in the random samples, and the seeds of the samples at each frequency. The same
# seed draws the same stocks at every frequency.
const fractions = [0.9, 0.8, 0.7, 0.6, 0.5]
const sample_seeds = Dict("monthly" => 1:20, "weekly" => 1:10, "daily" => 1:10)

# Mean weights ρ and tail probabilities α of the mean-CVaR problems
#       min - ρ mean(r·x) + (1 - ρ) CVaR_α(- r·x)
# over long-only, fully invested portfolios x.
const settings = [(ρ, α) for ρ in (0.1, 0.2, 0.3) for α in (0.05, 0.1, 0.2)]
const methods = ["SAA", "windowing", "smoothing", "WPF11", "WPF22"]
const grid_size = 40

# Scoring factors. Tuning lengths in years (0 is all earlier losses), tuning rules as the number of
# best parameters whose portfolios are averaged, and parameter ranges as a smallest effective sample
# size in months or every second value of the grid.
const tuning_lengths = [1, 2, 3, 5, 10, 0]
const tuning_rules = [1, 2, 3, 5]
const parameter_ranges = ["full", "ESS 3+", "ESS 6+", "ESS 12+", "ESS 24+", "half grid"]


# HPC jobs of each class in a fixed order, so the PBS array index picks one. A job is a pool, a
# frequency and a share of the pool with its seeds (seed 0 is the whole pool). A monthly job runs
# every seed of its share, and a weekly or daily job one seed. Class 2014 or 2000 holds the weekly
# and daily jobs of the pools formed that year.
function jobs(class)

        if class == "monthly"; return [(pool, "monthly", fraction, fraction == 1 ? [0] : collect(sample_seeds["monthly"])) for pool in pools for fraction in [1.0; fractions]]; end
        samples(frequency) = [(1.0, 0); [(fraction, seed) for fraction in fractions for seed in sample_seeds[frequency]]]

        return [(pool, frequency, fraction, [seed]) for pool in pools if endswith(pool, class) for frequency in ("weekly", "daily") for (fraction, seed) in samples(frequency)]
end

# Groups of runs scored together by crsp-portfolio-scores.jl, one per pool, frequency and share.
groups() = [(pool, frequency, fraction) for pool in pools for frequency in frequencies for fraction in [1.0; fractions]]

results_file(pool, frequency, fraction, seed) = "temp/crsp-results/$pool-$frequency-$fraction-seed$seed.jls"
scores_file(pool, frequency, fraction) = "temp/crsp-scores/$pool-$frequency-$fraction.csv"



# Returns of a pool's stocks, months or days × stocks, NaN once a stock has left, with their dates
# and PERMNOs. kind is monthly or daily.
function read_pool(pool, kind)

        dates = Date.(readlines("temp/crsp/$pool-$kind-dates.txt"))
        permnos = parse.(Int, readlines("temp/crsp/$pool-permnos.txt"))
        R = Matrix{Float64}(undef, length(dates), length(permnos))
        read!("temp/crsp/$pool-$kind-returns.bin", R)

        return (; dates, R, permnos)
end

# Indices of the dates in each calendar month or week.
function calendar_groups(dates, kind)

        key = kind == :monthly ? firstdayofmonth.(dates) : firstdayofweek.(dates)
        groups, start = UnitRange{Int}[], 1
        for d in 2:(length(dates) + 1)
                if d > length(dates) || key[d] != key[start]; push!(groups, start:(d - 1)); start = d; end
        end

        return groups
end

# Test periods of a pool as (first year, last year) of their decisions. Non-overlapping 3-year and
# 6-year blocks from 3 years after the pool is formed, and every third start year to the end of the
# data. A last block shorter than half the others joins the one before.
function test_periods(pool)

        first_year, last_year = parse(Int, pool[(end - 3):end]) + 3, 2026
        periods = Tuple{Int, Int}[]
        for span in (3, 6)
                blocks = [(start, min(start + span - 1, last_year)) for start in first_year:span:last_year]
                if blocks[end][2] - blocks[end][1] + 1 < span / 2; blocks = [blocks[1:(end - 2)]; (blocks[end - 1][1], last_year)]; end
                append!(periods, blocks)
        end
        append!(periods, [(start, last_year) for start in first_year:3:(last_year - 3)])

        return unique(periods)
end



log_spaced(start, stop, n) = exp.(range(log(start), log(stop), length = n))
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

# Grid of n penalties λ, log spaced from where the WPF weights on the cost matrix C have an
# effective sample size of smallest_size to where it is largest_share of the periods.
function calibrate_grid(C, n; smallest_size = 1.2, largest_share = 0.95)

        size_at(logλ) = effective_size(wpf_weights(C, exp(logλ)))
        function bisect(target)
                low, high = log(1e-8), log(1e10)
                for _ in 1:22; middle = (low + high) / 2; size_at(middle) < target ? (low = middle) : (high = middle); end
                return (low + high) / 2
        end

        return log_spaced(exp(bisect(smallest_size)), exp(bisect(largest_share * size(C, 1))), n)
end

# Mean-CVaR cost of equally likely losses, ρ times their mean plus 1 - ρ times the mean of their
# largest α share, with a fraction of the next loss when that share is not a whole number.
function pooled_cost(losses, ρ, α)

        n = length(losses)
        tail = α * n
        whole = floor(Int, tail)
        largest = partialsort!(collect(losses), 1:min(whole + 1, n); rev = true)
        cvar = (sum(largest[1:whole]) + (whole < n ? (tail - whole) * largest[whole + 1] : 0.0)) / tail

        return ρ * mean(losses) + (1 - ρ) * cvar
end
