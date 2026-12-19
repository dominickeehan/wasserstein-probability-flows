# Synthetic return processes for sweep-ex-post-return-processes-portfolio.jl and the functions that
# simulate them.



# Returns of several assets over market states, in units of the standard deviation of an asset's
# own noise. Each period draws one of K states with probabilities w. In state k asset i returns
#       μ + c[k] + a[i, k] + γ(k, K) * σ[i] * (f * z + ε[i])
# with z and ε[i] standard normal. The common returns c of the states are evenly spaced with a gap
# of Δ between the first and the last and a mean of zero. The own return a[i, k] of asset i in
# state k starts with standard deviation h(k, K), keeps a fraction φ(k, K) of itself each period
# and shifts by τ(k, K) times a standard normal draw. The other fields make the process messier and
# do nothing at these values.
base = (assets = 10,
        T = 100,                        # Length of the return history.
        w = [0.8, 0.2],                 # Starting probabilities of the states.
        μ = 0.1,                        # Average return of every asset.
        Δ = 4.0,                        # Gap between the common returns of the first and last state.
        h = (k, K) -> 1.0,              # Starting standard deviation of each own return of state k.
        φ = (k, K) -> 0.98,             # Fraction of each own return of state k kept per period.
        τ = (k, K) -> sqrt(1 - 0.98^2), # Standard deviation of each shift of the own returns of state k.
        κ = 0.0,                        # Correlation of an asset's own returns in neighbouring states.
        δ = 0.0,                        # Drift of each own return per period, up or down at random.
        p = 0.0,                        # Probability that an own return is redrawn each period.
        ω = 0.0,                        # Standard deviation of each shift of the common return of a state.
        γ = (k, K) -> 1.0,              # Noise scale of state k.
        f = 0.0,                        # Loading of every asset on the common noise z.
        ν = 0.0,                        # Standard deviation of each shift of the log noise scale σ[i] of an asset.
        tail = (0.0, 1.0),              # Probability of a turbulent period and its noise scale.
        q = 0.0,                        # Probability that a state repeats instead of being drawn afresh.
        η = 0.0,                        # Standard deviation of each period's shift of the state logits.
        cash = false)                   # Adds an asset that returns zero for certain.

# Own returns with a spread of h across assets at every period that turn over at rate 1 - φ. Either
# can be a number or a function of the state.
by_state(value) = value isa Function ? value : (k, K) -> value
turning(h, φ) = (h = by_state(h), φ = by_state(φ), τ = (k, K) -> by_state(h)(k, K) * sqrt(1 - by_state(φ)(k, K)^2))

# Own returns on a random walk with shifts of standard deviation s from a starting spread of h.
walking(h, s) = (h = by_state(h), φ = (k, K) -> 1.0, τ = by_state(s))

# Own returns with shifts of standard deviation s that turn over at rate 1 - φ, which fixes their
# spread. With φ = 1 they walk from a spread of 1.
shifting(s, φ) = φ == 1 ? walking(1.0, s) : turning(s / sqrt(1 - φ^2), φ)

# Standard normal draws for the own returns of every asset in every state. A negative correlation κ
# flips the sign of the part shared by an asset's states from each state to the next.
function own_draws(rng, m, K, κ)

        shared = randn(rng, m)
        draws = zeros(m, K)
        for k in 1:K; draws[:, k] = sqrt(abs(κ)) * (κ < 0 && iseven(k) ? -1 : 1) * shared + sqrt(1 - abs(κ)) * randn(rng, m); end

        return draws
end



# Returns of every period of the history and the distribution of the next period's returns, a
# mixture of normals. Component c has probability probabilities[c] and mean means[c, :], and the
# return of a portfolio x has standard deviation
#       scales[c] * sqrt(Σ_i (σ[i] * x[i])^2 + (Σ_i loadings[i] * x[i])^2).
function simulate_returns(rng, process)

        m, T, K = process.assets, process.T, length(process.w)
        positions = K == 1 ? [0.0] : [process.Δ * (K - k) / (K - 1) for k in 1:K]
        c = positions .- dot(process.w, positions)
        a = own_draws(rng, m, K, process.κ) .* [process.h(k, K) for k in 1:K]'
        slopes = process.δ * rand(rng, [-1.0, 1.0], m, K)
        logσ, logits, state = zeros(m), log.(process.w), 0
        state_probabilities() = (1 - process.q) * exp.(logits) / sum(exp.(logits)) + process.q * (1:K .== state)
        returns = Vector{Vector{Float64}}(undef, T)

        for t in 1:T

                # Return of period t.
                cumulative_probabilities = cumsum(t == 1 ? process.w : state_probabilities())
                state = findfirst(>=(rand(rng) * cumulative_probabilities[end]), cumulative_probabilities)
                scale = process.γ(state, K) * (rand(rng) < process.tail[1] ? process.tail[2] : 1.0)
                returns[t] = process.μ .+ c[state] .+ a[:, state] + scale * exp.(logσ) .* (process.f * randn(rng) .+ randn(rng, m))
                if process.cash; push!(returns[t], 0.0); end

                # Own returns, common returns, noise scales and state logits of period t + 1.
                shifts = own_draws(rng, m, K, process.κ)
                for k in 1:K
                        a[:, k] = process.φ(k, K) * a[:, k] + slopes[:, k] + process.τ(k, K) * shifts[:, k]
                        for i in 1:m; if rand(rng) < process.p; a[i, k] = process.h(k, K) * randn(rng); end; end

                end
                c += process.ω * randn(rng, K)
                logσ += process.ν * randn(rng, m)
                logits += process.η * randn(rng, K)

        end

        # Distribution of the returns of period T + 1, with calm components first and then turbulent ones.
        turbulent = process.tail[1] > 0
        means = reduce(vcat, [(process.μ .+ c[k] .+ a[:, k])' for k in 1:K])
        probabilities, scales = state_probabilities(), [process.γ(k, K) for k in 1:K]
        if turbulent
                means = [means; means]
                scales = [scales; process.tail[2] * scales]
                probabilities = [(1 - process.tail[1]) * probabilities; process.tail[1] * probabilities]
        end
        σ = exp.(logσ)
        loadings = process.f * σ
        if process.cash; means, σ, loadings = [means zeros(size(means, 1))], [σ; 0.0], [loadings; 0.0]; end

        return returns, (probabilities = probabilities, means = means, scales = scales, σ = σ, loadings = loadings)
end
