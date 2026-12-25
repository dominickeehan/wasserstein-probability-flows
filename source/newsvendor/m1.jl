# Fresh check of WPF11 against WPF22: small steps every period against rare jumps to a new level, one and two modes.
x(n, kind, ρ, f) = (; kind, dims = 10, probs = ones(Int, n), spacing = 200, s = 10, ρ, band = 100, f)
settings = [x(n, k, ρ, f) for n in 1:2 for (k, ρ, f) in ((:steady, 2, 1.0), (:steady, 4, 1.0), (:redraw, 0, 0.02), (:redraw, 0, 0.04))]
settings, [4.0]
