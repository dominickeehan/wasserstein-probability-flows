# First decision after 25% of the weeks of each chain (N + 4 weeks), 10 values, WPF11.
export EXPAND=1
A=temp/austria-prices; B=temp/australia-prices; H=temp/hong-kong-prices; C=temp/canada-prices; S=temp/purchase-timing/data-store; W=source/pricing/weekly-roll-all.jl
nice julia $W quarter-coles 37 150 $B/prices-coles.jls
nice julia $W quarter-woolworths 37 150 $B/prices-woolworths.jls
nice julia $W quarter-metro 32 150 $C/prices-metro.jls
nice julia $W quarter-walmart 32 150 $C/prices-walmart.jls
nice julia $W quarter-tandt 32 150 $C/prices-tandt.jls
nice julia $W quarter-galleria 32 150 $C/prices-galleria.jls
nice julia $W quarter-loblaws 28 150 $C/prices-loblaws.jls
nice julia $W quarter-nofrills 28 150 $C/prices-nofrills.jls
nice julia $W quarter-voila 28 150 $C/prices-voila.jls
nice julia $W quarter-saveonfoods 25 150 $C/prices-saveonfoods.jls
nice julia $W quarter-slovenia 27 150 $A/prices-short-sparSi.jls
nice julia $W quarter-hofer 28 150 $A/prices-short-hofer.jls
nice julia $W quarter-aeon 77 100 $H/prices-aeon.jls
nice julia $W quarter-watsons 77 100 $H/prices-watsons.jls
nice julia $W quarter-parknshop 77 100 $H/prices-parknshop.jls
nice julia $W quarter-jasons 77 100 $H/prices-jasons.jls
