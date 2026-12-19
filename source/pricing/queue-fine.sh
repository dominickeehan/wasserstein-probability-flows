export LOOKBACK=4 EXPAND=1 GRIDN=110 EXTRA=20
for c in sparSi hofer; do julia source/pricing/screen-rival-price-fine.jl temp/austria-prices/prices-short-$c.jls 26 4; done
