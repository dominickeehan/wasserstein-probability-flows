export EXPAND=1
A=temp/austria-prices; H=temp/hong-kong-prices; S=temp/purchase-timing/data-store; W=source/pricing/weekly-roll-all.jl
for c in parknshop watsons jasons aeon; do nice julia $W $c 104 100 $H/prices-$c.jls; done
nice julia $W billa 104 100 $A/prices-billa-a[abc].jls $A/prices-billa-2a[abc].jls
nice julia $W spar 104 100 $A/prices-spar-oa[abc].jls $A/prices-spar-2oa[abc].jls
