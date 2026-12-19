until [ -s temp/bidding/out/weekly-grid-metro.jls ]; do sleep 3; done; sleep 2
pkill -f "^zsh source/pricing/queue-grid.sh"; sleep 1; pkill -f "source/pricing/weekly-roll-grid.jl parknshop"
