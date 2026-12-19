A=temp/austria-prices; B=temp/australia-prices; H=temp/hong-kong-prices; C=temp/canada-prices; S=temp/purchase-timing/data-store; W=source/pricing/weekly-roll.jl
export EXPAND=1
for c in coles woolworths; do nice julia $W $c 52 60 $B/prices-$c.jls; done
nice julia $W slovenia 26 60 $A/prices-short-sparSi.jls
nice julia $W hofer 26 60 $A/prices-short-hofer.jls
for c in loblaws nofrills metro walmart saveonfoods voila tandt galleria; do nice julia $W $c 26 60 $C/prices-$c.jls; done
unset EXPAND
nice julia $W billa 104 30 $A/prices-billa-a[abc].jls $A/prices-billa-2a[abc].jls
nice julia $W spar 104 30 $A/prices-spar-oa[abc].jls $A/prices-spar-2oa[abc].jls
nice julia $W dominicks 104 30 $S/prices-store-ber.jls $S/prices-store-bjc.jls $S/prices-store-cer.jls $S/prices-store-cig.jls $S/prices-store-frj.jls $S/prices-store-lnd.jls $S/prices-store-oat.jls
for c in watsons aeon parknshop jasons; do nice julia $W $c 104 30 $H/prices-$c.jls; done
