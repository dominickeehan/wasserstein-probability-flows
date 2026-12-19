export EXPAND=1
A=temp/austria-prices; B=temp/australia-prices; H=temp/hong-kong-prices; C=temp/canada-prices; W=source/pricing/weekly-roll-grid.jl
nice julia $W coles 52 60 $B/prices-coles.jls
nice julia $W woolworths 52 60 $B/prices-woolworths.jls
nice julia $W metro 26 60 $C/prices-metro.jls
nice julia $W parknshop 104 30 $H/prices-parknshop.jls
nice julia $W spar 104 30 $A/prices-spar-oa[abc].jls $A/prices-spar-2oa[abc].jls
nice julia $W billa 104 30 $A/prices-billa-a[abc].jls $A/prices-billa-2a[abc].jls
