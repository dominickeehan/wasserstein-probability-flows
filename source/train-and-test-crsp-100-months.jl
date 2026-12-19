using Distributed, Serialization, Printf
addprocs(parse(Int, get(ENV, "NCPUS", "6")))
include("crsp-portfolio-functions.jl")

# Finds the mean-CVaR portfolios of SAA, WPF11 and WPF22 on returns over periods of h months of a
# CRSP pool of 2000 and their losses in the next period, for score-crsp-100-months.jl. Periods do not
# overlap and start in January 2000. A decision at the start of each period holds its portfolio for
# the period. With monthly returns it weights the last 100 months and decisions start after 100
# months. With longer periods it weights every earlier period and decisions start after 5 years. The
# menu of a decision is the stocks of the sample with returns in every month of its weighted periods
# and in its first month. A stock that leaves during a period earns nothing after it leaves. Run it
# from the repository root with
#       julia --threads=n source/train-and-test-crsp-100-months.jl h pool fraction seeds ...
# with one or more triples of pool, fraction and seeds, where seeds is a range such as 1:10 and seed
# 0 is the whole pool. NCPUS sets the number of worker processes (6). Seeds whose results file exists
# are skipped.



# Months each decision learns from with monthly returns and years before the first decision with
# longer periods, the WPF methods and the number of penalties in each WPF grid.
const history_length = 100
const years_before_decisions = 5
const wpf_methods = ["WPF11", "WPF22"]
const number_of_penalties = 30

# Mean weights ρ and tail probabilities α of the mean-CVaR problems
#       min - ρ mean(r·x) + (1 - ρ) CVaR_α(- r·x)
# over long-only, fully invested portfolios x.
const window_settings = [(ρ, α) for ρ in (0.1, 0.2) for α in (0.1, 0.2)]

@everywhere using JuMP, Gurobi, LinearAlgebra
@everywhere BLAS.set_num_threads(1)
@everywhere begin

        # One Gurobi environment for each worker process, started without the licence banner.
        const environment = Gurobi.Env(Dict{String, Any}("OutputFlag" => 0))
        const returns = Ref{Matrix{Float64}}()
        const menus = Ref{Vector{Vector{Int}}}()
        set_run(R, stock_menus) = (returns[] = R; menus[] = stock_menus; nothing)

        # Mean-CVaR portfolios of the decision in period t over its menu for each setting (ρ, α), from
        # the periods before it weighted by w, and their losses in period t. Equal weights are used if
        # the solver finds no optimum.
        function solve_decision(w, t, settings)

                R, menu = returns[], menus[][t]
                periods = (t - length(w)):(t - 1)
                keep = findall(>(1e-9), w)
                X, p = R[periods[keep], menu], w[keep] ./ sum(w[keep])
                N, m = size(X)
                model = Model(() -> Gurobi.Optimizer(environment))
                set_attribute(model, "Threads", 1)
                @variable(model, x[1:m] >= 0)
                @variable(model, τ)
                @variable(model, z[1:N] >= 0)
                @constraint(model, sum(x) == 1)
                @constraint(model, z .>= -(X * x) .- τ)
                mean_return = X' * p
                losses, failures = Float64[], 0
                for (ρ, α) in settings
                        @objective(model, Min, -ρ * dot(mean_return, x) + (1 - ρ) * τ + (1 - ρ) / α * dot(p, z))
                        optimize!(model)
                        solved = termination_status(model) == MOI.OPTIMAL
                        failures += !solved
                        push!(losses, -dot(R[t, menu], solved ? value.(x) : fill(1 / m, m)))
                end

                return losses, failures
        end

end

# Distances between the periods weighted by the decision in period t, the mean absolute difference
# (WPF11) and the root mean square difference (WPF22) of the returns of its menu, scaled so that
# their median is 1, and the cost matrix of each WPF method.
function cost_matrices(R, menu, t, T)

        X = permutedims(R[(t - T):(t - 1), menu])
        D1 = [mean(abs(X[a, i] - X[a, j]) for a in axes(X, 1)) for i in 1:T, j in 1:T]
        D2 = [sqrt(mean(abs2(X[a, i] - X[a, j]) for a in axes(X, 1))) for i in 1:T, j in 1:T]
        scaled(D) = D ./ median([D[i, j] for j in 2:T for i in 1:(j - 1)])

        return Dict("WPF11" => scaled(D1), "WPF22" => squared_costs(scaled(D2)))
end



h = parse(Int, ARGS[1])
runs = [(ARGS[i], parse(Float64, ARGS[i + 1]), collect(eval(Meta.parse(ARGS[i + 2])))) for i in 2:3:length(ARGS)]
folder = "temp/crsp-100-months/$h-month-returns"
mkpath(folder)

for (pool, fraction, seeds) in runs, seed in seeds

        data = read_pool(pool, "monthly")
        M = length(data.permnos)
        file = "$folder/$pool-$fraction-seed$seed.jls"
        if isfile(file); continue; end
        started = time()
        stocks = seed == 0 ? collect(1:M) : sort(randperm(Xoshiro(seed), M)[1:round(Int, fraction * M)])
        R = data.R[:, stocks]

        # Months of each whole period, its first date and its returns, compounded up to the month a
        # stock leaves and NaN once it has left. Monthly returns are kept as they are.
        months = [((k - 1) * h + 1):(k * h) for k in 1:div(length(data.dates), h)]
        dates = [data.dates[first(m)] for m in months]
        G = h == 1 ? R : [isnan(R[first(m), a]) ? NaN : prod(1 .+ filter(!isnan, R[m, a])) - 1 for m in months, a in axes(R, 2)]

        # Decisions, the number of periods each weights and its menu.
        decisions = collect((h == 1 ? history_length + 1 : div(12 * years_before_decisions, h) + 1):length(months))
        T = Dict(t => h == 1 ? history_length : t - 1 for t in decisions)
        menus = [t in decisions ? findall(a -> !any(isnan, view(R, first(months[t - T[t]]):first(months[t]), a)), axes(R, 2)) : Int[] for t in eachindex(months)]
        @everywhere set_run($G, $menus)

        # Cost matrices of every decision and WPF penalties of every decision, grids[method][d]. With
        # monthly returns every decision uses the grid of the first decision, which uses only its 100
        # months. With longer periods the number of weighted periods grows, so each decision gets a
        # grid from its own periods that spans the same effective sample sizes.
        C = Vector{Dict{String, Matrix{Float64}}}(undef, length(decisions))
        Threads.@threads :greedy for d in eachindex(decisions); C[d] = cost_matrices(G, menus[decisions[d]], decisions[d], T[decisions[d]]); end
        grids = Dict(method => [Float64[] for t in decisions] for method in wpf_methods)
        for method in wpf_methods
                if h == 1; grids[method] .= Ref(calibrate_grid(C[1][method], number_of_penalties)); continue; end
                Threads.@threads :greedy for d in eachindex(decisions); grids[method][d] = calibrate_grid(C[d][method], number_of_penalties); end
        end

        # Weights of the periods before each decision for every method and parameter,
        # W[method][k][d] for parameter k and decision d.
        W = Dict("SAA" => [[fill(1 / T[t], T[t]) for t in decisions]])
        for method in wpf_methods; W[method] = [[Float64[] for t in decisions] for k in 1:number_of_penalties]; end
        tasks = [(method, k, d) for method in wpf_methods for k in 1:number_of_penalties for d in eachindex(decisions)]
        Threads.@threads :greedy for (method, k, d) in tasks; W[method][k][d] = wpf_weights(C[d][method], grids[method][d][k]); end
        ess = Dict(method => [effective_size(W[method][k][d]) for d in eachindex(decisions), k in eachindex(W[method])] for method in keys(W))
        @printf("%s %.1f seed %d, %d-month returns: weights after %.0f s\n", pool, fraction, seed, h, time() - started); flush(stdout)

        # Loss in every period under every parameter for each setting, periods × parameters, NaN before
        # the first decision.
        L = Dict(setting => Dict{String, Matrix{Float64}}() for setting in window_settings)
        failed_portfolios = Ref(0)
        for method in ["SAA"; wpf_methods]
                K = length(W[method])
                tasks = [(d, k) for d in eachindex(decisions) for k in 1:K]
                inputs = [(W[method][k][d], decisions[d], window_settings) for (d, k) in tasks]
                solved = pmap(input -> solve_decision(input...), inputs; batch_size = max(1, min(40, div(length(tasks), 20 * nworkers()))))
                for setting in window_settings; L[setting][method] = fill(NaN, length(months), K); end
                for ((d, k), (losses, failures)) in zip(tasks, solved)
                        failed_portfolios[] += failures
                        for (i, setting) in enumerate(window_settings); L[setting][method][decisions[d], k] = losses[i]; end
                end
                @printf("        %s after %.0f s\n", method, time() - started); flush(stdout)

        end

        # Save under a temporary name first, so a run killed while writing leaves no results file.
        serialize(file * ".part", (; L, ess, grids, dates, decisions, h, menu_sizes = length.(menus[decisions]), stocks = data.permnos[stocks], pool, fraction, seed, failed_weights = failed_weights[], failed_portfolios = failed_portfolios[]))
        mv(file * ".part", file; force = true)
        @printf("done %s %.1f seed %d, %d-month returns, after %.0f s, failed weight solves %d, failed portfolios %d\n", pool, fraction, seed, h, time() - started, failed_weights[], failed_portfolios[]); flush(stdout)
end
