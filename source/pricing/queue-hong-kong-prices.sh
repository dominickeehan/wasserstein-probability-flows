export LOOKBACK=4
for c in watsons aeon parknshop jasons; do julia source/pricing/screen-rival-price.jl temp/hong-kong-prices/prices-$c.jls 104 4; done
