export EXPAND=1
for s in 0 4 8; do for m in 0 1 4; do nice julia source/pricing/weekly-roll-all.jl sim-s$s-m$m 52 60 temp/bidding/simulated/prices-s$s-m$m.jls; done; done
