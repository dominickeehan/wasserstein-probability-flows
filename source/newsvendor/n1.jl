# Two and three equally likely modes with less directional shifts. kind :turn reverses with chance f per period, :walk has normal shifts.
x(n, kind, f, ρ) = (; kind, dims = 10, probs = ones(Int, n), spacing = 200, s = 10, ρ, band = 100, stay = 0.0, f)
settings = [x(n, k, f, ρ) for n in 2:3 for ρ in (4, 10) for (k, f) in ((:turn, 0.0), (:turn, 0.05), (:turn, 0.1), (:turn, 0.2), (:turn, 0.5), (:walk, 0.0))]
settings, [2.0, 4.0]
