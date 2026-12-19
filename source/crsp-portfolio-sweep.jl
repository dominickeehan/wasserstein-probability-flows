using Distributed, Serialization, Printf
addprocs(parse(Int, get(ENV, "NCPUS", "6")))
include("crsp-portfolio-functions.jl")

# Runs one job of the job list in crsp-portfolio-functions.jl for crsp-portfolio-scores.jl. For one
# pool, frequency and sample of stocks it finds the mean-CVaR portfolio of every method, parameter
# and setting at every decision, and saves the loss of every parameter in every unit and the
# effective sample size of its weights at every decision. The menu of each decision is the stocks of
# the pool still listed at its start, and WPF distances between periods are computed on that menu.
# Run it from the repository root with
#       julia --threads=n source/crsp-portfolio-sweep.jl class index
# where class is monthly, 2014 or 2000 and index is the job's place in jobs(class) from 0. NCPUS
# sets the number of worker processes (6). Seeds whose results file exists are skipped.

@everywhere using JuMP, Gurobi, LinearAlgebra
@everywhere BLAS.set_num_threads(1)
@everywhere begin

        # One Gurobi environment for each worker process, started without the licence banner.
        const environment = Gurobi.Env(Dict{String, Any}("OutputFlag" => 0))
        const scenarios = Ref{Matrix{Float64}}()
        const menus = Ref{Vector{Vector{Int}}}()
        const unit_blocks = Ref{Vector{UnitRange{Int}}}()
        set_run(S, stock_menus, blocks) = (scenarios[] = S; menus[] = stock_menus; unit_blocks[] = blocks; nothing)

        # Mean-CVaR portfolios of the decision at block b over the stocks listed at its start for each
        # setting (ρ, α), from the earlier units weighted by the block weights w, and their losses on
        # the held units. Each unit gets an equal share of its block's weight. A stock that leaves
        # during the held units earns nothing after it leaves. Equal weights are used if the solver
        # finds no optimum.
        function solve_decision(w, b, held, settings)

                S, menu, blocks = scenarios[], menus[][b], unit_blocks[]
                weights = zeros(last(blocks[length(w)]))
                for t in eachindex(w); weights[blocks[t]] .= w[t] / length(blocks[t]); end
                keep = findall(>(1e-9), weights)
                X, p = S[keep, menu], weights[keep] ./ sum(weights[keep])
                Y = replace(S[held, menu], NaN => 0.0)
                N, m = size(X)
                model = Model(() -> Gurobi.Optimizer(environment))
                set_attribute(model, "Threads", 1)
                @variable(model, x[1:m] >= 0)
                @variable(model, τ)
                @variable(model, z[1:N] >= 0)
                @constraint(model, sum(x) == 1)
                @constraint(model, z .>= -(X * x) .- τ)
                mean_return = X' * p
                losses, failures = Vector{Float32}[], 0
                for (ρ, α) in settings
                        @objective(model, Min, -ρ * dot(mean_return, x) + (1 - ρ) * τ + (1 - ρ) / α * dot(p, z))
                        optimize!(model)
                        solved = termination_status(model) == MOI.OPTIMAL
                        failures += !solved
                        push!(losses, Float32.(-(Y * (solved ? value.(x) : fill(1 / m, m)))))
                end

                return losses, failures
        end

end

# Mean absolute feature difference between blocks 1 to L of stock a, added to total.
function add_stock!(total, F, a, L)

        features = size(F, 1)
        for j in 2:L, i in 1:(j - 1)
                d = 0.0
                for f in 1:features; d += abs(F[f, i, a] - F[f, j, a]); end
                total[i, j] += d / features; total[j, i] += d / features
        end

end

# Distances scaled so that their median is 1, and the costs of each WPF method.
scaled(D) = D ./ median([D[i, j] for j in 2:size(D, 1) for i in 1:(j - 1)])
costs(D, method) = method == "WPF22" ? squared_costs(D) : D



class, index = ARGS[1], parse(Int, ARGS[2])
pool, frequency, fraction, seeds = jobs(class)[index + 1]
data = read_pool(pool, frequency == "monthly" ? "monthly" : "daily")
dates, M = data.dates, length(data.permnos)
mkpath("temp/crsp-results")

# Units of the scenarios and blocks of units that get one weight. Monthly runs have months as units
# and blocks. Weekly runs have weeks compounded from the daily returns as units and blocks, with a
# portfolio every 4 weeks. Daily runs have days as units and months as blocks. Rows of the data in
# each block.
if frequency == "monthly"; units = [d:d for d in eachindex(dates)]; blocks = [u:u for u in eachindex(units)]; step, per_year = 1, 12
elseif frequency == "weekly"; units = calendar_groups(dates, :weekly); blocks = [u:u for u in eachindex(units)]; step, per_year = 4, 52
else; units = [d:d for d in eachindex(dates)]; blocks = calendar_groups(dates, :monthly); step, per_year = 1, 12; end
B = length(blocks)
block_rows = [first(units[first(g)]):last(units[last(g)]) for g in blocks]
months_per_block = frequency == "weekly" ? 12 / 52 : 1.0

# Decisions from a year after the pool is formed, the units each one holds, and the number of blocks
# before the first test period, which set the WPF grids.
decisions = collect((per_year + 1):step:B)
held(b) = first(blocks[b]):last(blocks[min(b + step - 1, B)])
pretest_blocks = count(b -> year(dates[first(block_rows[b])]) < parse(Int, pool[(end - 3):end]) + 3, 1:B)

for seed in seeds

        file = results_file(pool, frequency, fraction, seed)
        if isfile(file); continue; end
        started = time()
        stocks = seed == 0 ? collect(1:M) : sort(randperm(Xoshiro(seed), M)[1:round(Int, fraction * M)])
        R = data.R[:, stocks]
        n = length(stocks)

        # Returns of each unit, NaN once a stock has left, the stocks listed at the start of each block
        # and the last block each stock is listed at.
        S = frequency == "weekly" ? reduce(vcat, [[isnan(R[first(u), a]) ? NaN : prod(1 .+ filter(!isnan, R[u, a])) - 1 for a in 1:n]' for u in units]) : R
        menus = [findall(!isnan, R[first(block_rows[b]), :]) for b in 1:B]
        last_block = [findlast(b -> !isnan(R[first(block_rows[b]), a]), 1:B) for a in 1:n]
        @everywhere set_run($S, $menus, $blocks)

        # Features of each block and stock, features × blocks × stocks. Its return for monthly and weekly
        # runs, and nine quantiles of its daily returns for daily runs.
        if frequency == "daily"
                F = fill(NaN, 9, B, n)
                for b in 1:B, a in 1:n; if !isnan(R[first(block_rows[b]), a]); F[:, b, a] = quantile(filter(!isnan, R[block_rows[b], a]), (0.5:1:8.5) ./ 9); end; end
        else
                F = reshape(S, 1, B, n)
        end

        # Grids of the parameters. Window sizes and smoothing rates span every reasonable choice. WPF
        # grids come from the distances between the blocks before the first test period of the stocks
        # listed throughout them, so they use no later data.
        grids = Dict("SAA" => [0.0], "windowing" => Float64.(unique(ceil.(Int, log_spaced(1, B, grid_size)))), "smoothing" => log_spaced(1e-4, 0.95, grid_size))
        total = zeros(pretest_blocks, pretest_blocks)
        for a in menus[pretest_blocks]; add_stock!(total, F, a, pretest_blocks); end
        for method in ("WPF11", "WPF22"); grids[method] = calibrate_grid(costs(scaled(total), method), grid_size); end

        # Weights of the earlier blocks at each decision for every method and parameter,
        # W[method][k][d] for parameter k and decision d.
        W = Dict{String, Vector{Vector{Vector{Float64}}}}()
        W["SAA"] = [[fill(1 / (b - 1), b - 1) for b in decisions]]
        W["windowing"] = [[(w = zeros(b - 1); w[max(1, b - Int(s)):(b - 1)] .= 1; w ./ sum(w)) for b in decisions] for s in grids["windowing"]]
        W["smoothing"] = [[(w = [(1 - r)^(b - 1 - t) for t in 1:(b - 1)]; w ./ sum(w)) for b in decisions] for r in grids["smoothing"]]
        for method in ("WPF11", "WPF22"); W[method] = [[Float64[] for b in decisions] for λ in grids[method]]; end

        # WPF weights from the distances between the earlier blocks of each decision, the mean over the
        # stocks of its menu of their mean absolute feature difference, scaled so that the median is 1.
        # Stocks only leave, so the sum over the menu is built from the last decision back, adding each
        # stock once.
        total = zeros(B, B)
        added = falses(n)
        for d in reverse(eachindex(decisions))
                b = decisions[d]
                for a in menus[b]; if !added[a]; add_stock!(total, F, a, last_block[a] - 1); added[a] = true; end; end
                D = scaled(total[1:(b - 1), 1:(b - 1)] ./ length(menus[b]))
                C = Dict(method => costs(D, method) for method in ("WPF11", "WPF22"))
                Threads.@threads :greedy for (method, k) in [(method, k) for method in ("WPF11", "WPF22") for k in 1:grid_size]; W[method][k][d] = wpf_weights(C[method], grids[method][k]); end
        end
        ess = Dict(method => Float32[effective_size(W[method][k][d]) for d in eachindex(decisions), k in eachindex(W[method])] for method in methods)
        @printf("%s %s %.1f seed %d: weights after %.0f s\n", pool, frequency, fraction, seed, time() - started); flush(stdout)

        # Loss of every unit under every parameter for each setting, units × parameters, NaN before the
        # first decision.
        L = Dict(setting => Dict{String, Matrix{Float32}}() for setting in settings)
        failed_portfolios = Ref(0)
        for method in methods
                K = length(W[method])
                tasks = [(d, k) for d in reverse(eachindex(decisions)) for k in 1:K]
                inputs = [(W[method][k][d], decisions[d], collect(held(decisions[d])), settings) for (d, k) in tasks]
                solved = pmap(input -> solve_decision(input...), inputs; batch_size = max(1, min(40, div(length(tasks), 20 * nworkers()))))
                losses = Dict(setting => fill(NaN32, length(units), K) for setting in settings)
                for ((d, k), (loss, failures)) in zip(tasks, solved)
                        failed_portfolios[] += failures
                        for (i, setting) in enumerate(settings); losses[setting][held(decisions[d]), k] .= loss[i]; end
                end
                for setting in settings; L[setting][method] = losses[setting]; end
                @printf("        %s after %.0f s\n", method, time() - started); flush(stdout)

        end

        # Save under a temporary name first, so a job killed while writing leaves no results file.
        serialize(file * ".part", (; L, ess, grids, unit_dates = [dates[first(u)] for u in units], held = [held(b) for b in decisions], months_per_block, stocks = data.permnos[stocks], pool, frequency, fraction, seed, failed_weights = failed_weights[], failed_portfolios = failed_portfolios[]))
        mv(file * ".part", file; force = true)
        @printf("done %s %s %.1f seed %d after %.0f s, failed weight solves %d, failed portfolios %d\n", pool, frequency, fraction, seed, time() - started, failed_weights[], failed_portfolios[]); flush(stdout)
end
