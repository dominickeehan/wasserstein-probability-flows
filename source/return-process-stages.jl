# Stages of return processes for sweep-ex-post-return-processes-portfolio.jl, as lists of
# (name, level, process). Needs return-processes.jl.



stages = Dict()

# Check of the set-up on the base process with fixed own returns, with turning own returns and with
# one state.
stages["pilot"] = [("Base", "φ = 1", merge(base, turning(1.0, 1.0))),
                   ("Base", "φ = 0.98", base),
                   ("One state", "φ = 0.98", merge(base, (w = [1.0],)))]

# Probability of the bad state, gap between the states and speed at which own returns turn over,
# with changes to which state moves and how an asset's own returns in the two states relate.
bad(k, K) = k == K
stages["states"] = [[("States", "w = $w, Δ = $Δ, φ = $φ", merge(base, (w = [1 - w, w], Δ = Δ), turning(1.0, φ))) for w in [0.5, 0.2, 0.1, 0.05] for Δ in [4.0, 8.0] for φ in [0.98, 0.9]];
                    [("Bad state moves", "w = $w", merge(base, (w = [1 - w, w],), turning(1.0, (k, K) -> bad(k, K) ? 0.9 : 1.0))) for w in [0.2, 0.05]];
                    [("Good state moves", "w = $w", merge(base, (w = [1 - w, w],), turning(1.0, (k, K) -> bad(k, K) ? 1.0 : 0.9))) for w in [0.2, 0.05]];
                    [("Risk premium", "w = $w, φ = $φ", merge(base, (w = [1 - w, w], κ = -0.7), turning(1.0, φ))) for w in [0.2, 0.05] for φ in [0.98, 0.9]];
                    [("Wide bad state", "w = $w", merge(base, (w = [1 - w, w],), turning((k, K) -> bad(k, K) ? 3.0 : 1.0, 0.9))) for w in [0.2, 0.05]];
                    [("Three states", "w = $w", merge(base, (w = w, Δ = 8.0), turning(1.0, 0.9))) for w in [[1, 1, 1] / 3, [0.6, 0.3, 0.1]]];
                    [("One state", "φ = 0.9", merge(base, (w = [1.0],), turning(1.0, 0.9)))]]

# Size of the shifts of the own returns against the noise and the rate at which they turn over,
# with a bad state of probability 0.2 far from the good state.
stages["shifts"] = [("Shifts", "s = $s, φ = $φ", merge(base, (Δ = 8.0,), shifting(s, φ))) for φ in [1.0, 0.98, 0.9, 0.7] for s in [0.1, 0.2, 0.5, 1.0, 2.0]]

# Processes far and mid have a bad state of probability 0.2 far from the good state. In mid the own
# returns shift by half the noise each period, which spreads them by 2.5 across assets.
far = merge(base, (Δ = 8.0,))
mid = merge(far, shifting(0.5, 0.98))

# Other numbers and probabilities of states with shifts of half the noise or equal to it.
stages["fast-states"] = [(name, "s = $s", merge(far, (w = w,), shifting(s, 0.98))) for (name, w) in [("One state", [1.0]), ("Bad state 0.5", [0.5, 0.5]), ("Bad state 0.1", [0.9, 0.1]), ("Bad state 0.05", [0.95, 0.05]),
                                                                                                    ("Three equal states", [1, 1, 1] / 3), ("Three states 0.6 0.3 0.1", [0.6, 0.3, 0.1])] for s in [0.5, 1.0]]

# Processes for a fine sweep of the tail probability α of the problem around the probability of the
# bad state or states.
stages["tail"] = [("Bad state 0.2", "s = 0.5", mid),
                  ("Bad state 0.2", "s = 0.2", far),
                  ("Bad state 0.1", "s = 0.5", merge(mid, (w = [0.9, 0.1],))),
                  ("Bad state 0.5", "s = 0.5", merge(mid, (w = [0.5, 0.5],))),
                  ("Three states 0.6 0.3 0.1", "s = 0.5", merge(mid, (w = [0.6, 0.3, 0.1],))),
                  ("One state", "s = 0.5", merge(mid, (w = [1.0],)))]

# Messier versions of mid. The fixed own returns keep its spread without shifting.
fixed = (h = (k, K) -> 2.5, φ = (k, K) -> 1.0, τ = (k, K) -> 0.0)
stages["structure"] = [[("Gap", "Δ = $Δ", merge(mid, (Δ = Δ,))) for Δ in [0.0, 2.0, 4.0]];
                       [("Gap with s = 0.2", "Δ = $Δ", merge(far, (Δ = Δ,))) for Δ in [0.0, 1.0, 2.0]];
                       [("Common noise", "f = $f", merge(mid, (f = f,))) for f in [1.0, 2.0, 4.0]];
                       [("Noisy bad state", "γ = $γ", merge(mid, (γ = (k, K) -> bad(k, K) ? γ : 1.0,))) for γ in [2.0, 4.0]];
                       [("Turbulent periods", "5% at 3", merge(mid, (tail = (0.05, 3.0),)))];
                       [("Lasting states", "q = $q", merge(mid, (q = q,))) for q in [0.3, 0.6, 0.9]];
                       [("Drifting weights", "η = $η", merge(mid, (η = η,))) for η in [0.1, 0.3]];
                       [("Drifting noise", "ν = $ν", merge(mid, (ν = ν,))) for ν in [0.05, 0.1]];
                       [("Redrawn own returns", "p = $p", merge(mid, fixed, (p = p,))) for p in [0.01, 0.03]];
                       [("Moving states", "ω = $ω", merge(mid, (ω = ω,))) for ω in [0.2, 0.5]];
                       [("Trends", "δ = $δ", merge(mid, fixed, (δ = δ,))) for δ in [0.05, 0.1]];
                       [("Own returns across states", "κ = $κ", merge(mid, (κ = κ,))) for κ in [-0.7, 0.7, 1.0]];
                       [("Bad state moves", "", merge(mid, (φ = (k, K) -> bad(k, K) ? 0.98 : 1.0, τ = (k, K) -> bad(k, K) ? 0.5 : 0.0)))];
                       [("Good state moves", "", merge(mid, (φ = (k, K) -> bad(k, K) ? 1.0 : 0.98, τ = (k, K) -> bad(k, K) ? 0.0 : 0.5)))];
                       [("Cash", "", merge(mid, (cash = true,)))]]

# Number of assets and length of the history.
stages["size"] = [[("Assets", "$assets", merge(mid, (assets = assets,))) for assets in [3, 5, 20, 50, 100]];
                  [("History", "T = $T", merge(mid, (T = T,))) for T in [50, 200]];
                  [("Assets and history", "100 assets, T = 50", merge(mid, (assets = 100, T = 50)))]]

# Persistence of the own returns between φ = 0.9 and a random walk, with shifts of half the noise
# or equal to it.
stages["persistence"] = [("Persistence", "s = $s, φ = $φ", merge(far, shifting(s, φ))) for φ in [0.95, 0.99, 0.995] for s in [0.5, 1.0]]

# Rough sketches of three kinds of real assets, in units of the own noise of one asset in the good
# state. The magnitudes are illustrations and are not estimated from data. Monthly stocks have a
# sell-off state about one noise from the good state, market noise within each state and sell-off
# returns that differ little across stocks. Industry portfolios diversify most of the own noise
# away, which widens the gap and the spread of sell-off returns in units of the noise. Carry
# strategies earn a steady premium with little noise that drifts, and lose more in a rare crash the
# higher their premium.
by_badness(bad_value, good_value) = (k, K) -> bad(k, K) ? bad_value : good_value
stages["sketches"] = [("Monthly stocks", "", merge(base, (assets = 30, Δ = 1.0, f = 0.4), turning(by_badness(0.3, 0.1), 0.99))),
                      ("Industry portfolios", "", merge(base, (assets = 30, Δ = 3.0, f = 1.0), turning(by_badness(1.3, 0.3), 0.98))),
                      ("Industry portfolios", "no market noise", merge(base, (assets = 30, Δ = 3.0), turning(by_badness(1.3, 0.3), 0.98))),
                      ("Industry portfolios", "wider sell-off returns", merge(base, (assets = 30, Δ = 3.0, f = 1.0), turning(by_badness(2.6, 0.3), 0.98))),
                      ("Carry strategies", "", merge(base, (w = [0.9, 0.1], Δ = 10.0, f = 1.0, κ = -0.7, γ = by_badness(4.0, 1.0)), turning(by_badness(6.0, 2.0), 0.98))),
                      ("Carry strategies", "premium turns faster", merge(base, (w = [0.9, 0.1], Δ = 10.0, f = 1.0, κ = -0.7, γ = by_badness(4.0, 1.0)), turning(by_badness(6.0, 2.0), 0.9)))]

# Processes with the coordinates measured on Ken French portfolios by
# temp/portfolio-data/scripts/profile-by-gap.jl, with the bad state as the worst fifth of periods by
# average return. In units of the own noise these are the gap between the states, the common noise,
# the noise scale of the bad state, the probability that a state repeats and the spread and
# persistence of the own returns of the bad state. The last three move the weekly momentum deciles
# towards process mid one step at a time.
measured(assets, Δ, f, γ, q, spread, φ) = merge(base, (assets = assets, Δ = Δ, f = f, q = q, γ = by_badness(γ, 1.0)), turning(by_badness(spread, 0.2), φ))
stages["calibrated"] = [("30 industries", "daily", measured(30, 1.7, 0.8, 1.3, 0.14, 0.6, 1.0)),
                        ("30 industries", "monthly", measured(30, 2.2, 0.9, 1.1, 0.08, 0.6, 0.99)),
                        ("Momentum deciles", "daily", measured(10, 3.2, 1.5, 1.4, 0.14, 1.05, 0.995)),
                        ("Momentum deciles", "weekly", measured(10, 3.3, 1.5, 1.3, 0.1, 1.0, 0.98)),
                        ("Momentum deciles", "weekly, bad spread × 3", measured(10, 3.3, 1.5, 1.3, 0.1, 3.0, 0.98)),
                        ("Momentum deciles", "weekly, both spreads 2.5", merge(measured(10, 3.3, 1.5, 1.3, 0.1, 1.0, 0.98), turning(2.5, 0.98))),
                        ("Momentum deciles", "weekly, states far apart", merge(measured(10, 3.3, 1.5, 1.3, 0.1, 1.0, 0.98), (Δ = 8.0, f = 0.0)))]

# Processes whose coordinates match those of the weekly momentum deciles and the monthly 30
# industries when measured in the same way, found by temp/portfolio-data/scripts/match-calibration.jl.
stages["matched"] = [("Momentum deciles weekly", "Δ = 4.5, spread 1.0", measured(10, 4.5, 1.5, 1.0, 0.1, 1.0, 0.98)),
                     ("Momentum deciles weekly", "Δ = 3.5, spread 1.4", measured(10, 3.5, 1.5, 1.0, 0.1, 1.4, 0.98)),
                     ("30 industries monthly", "Δ = 2.5, spread 1.0", measured(30, 2.5, 1.0, 1.3, 0.1, 1.0, 0.99)),
                     ("30 industries monthly", "Δ = 3.5, spread 0.6", measured(30, 3.5, 1.0, 1.0, 0.1, 0.6, 0.99))]
