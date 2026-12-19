export LOOKBACK=4 EXPAND=1 GRIDN=110 EXTRA=80
until grep -q "jasons" temp/hong-kong-prices/log.txt; do sleep 5; done
for c in loblaws nofrills metro walmart saveonfoods voila tandt galleria; do julia source/pricing/screen-rival-price.jl temp/canada-prices/prices-$c.jls 26 4; done
