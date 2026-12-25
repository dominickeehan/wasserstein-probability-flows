x(n, dims, ρ) = (; kind = :steady, dims, probs = ones(Int, n), spacing = 200, s = 10, ρ, band = 100, f = 0.0)
settings = [[x(n, 10, ρ) for ρ in (0, 2, 4, 6, 8, 10) for n in 1:3]; [x(n, d, 4) for d in (1, 2, 5) for n in 1:4]; [x(4, 10, 4)]]
settings, [(b, Inf) for b in (4.0, 5.0)]
