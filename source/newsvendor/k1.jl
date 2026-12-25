# Two equally likely modes, 10 items, ρ = 4 and an underage cost of 4, then one change at a time. Cost 1 puts the order between the modes.
base = (; kind = :item, dims = 10, probs = [1, 1], spacing = 200, s = 10, ρ = 4, band = 100, stay = 0.0, f = 1.0)
settings = [base, (; base..., ρ = 0), (; base..., probs = [1]), (; base..., stay = 0.5), (; base..., stay = 0.8), (; base..., spacing = 100), (; base..., spacing = 0)]
settings, [1.0, 2.0, 4.0]
