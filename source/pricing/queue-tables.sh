#!/bin/bash
# Compact tables (final-table.jl) of the 600 products with the 4-week regular price for other
# holding periods, the tracking cost rule and shorter tuning windows.
cd "$(dirname "$0")/../.."
D=temp/bidding/out; S=temp/bidding/dumps
B=""; P=""
for q in aa ab ac 2aa 2ab 2ac; do B="$B $D/rival-billa-$q-look4-N104-every4.jls"; done
for q in oaa oab oac 2oaa 2oab 2oac; do P="$P $D/rival-spar-$q-look4-N104-every4.jls"; done
for c in billa spar; do
        if [ $c = billa ]; then F=$B; else F=$P; fi
        HORIZON=4 DUMP=$S/$c-300-hold4.jls julia source/pricing/pooled-general.jl $F > /dev/null 2>&1
        HORIZON=1 DUMP=$S/$c-300-hold1.jls julia source/pricing/pooled-general.jl $F > /dev/null 2>&1
        RULE=2 DUMP=$S/$c-300-tracking.jls julia source/pricing/pooled-general.jl $F > /dev/null 2>&1
        for k in 26 52 104; do TUNE=$k DUMP=$S/$c-300-tune$k.jls julia source/pricing/pooled-general.jl $F > /dev/null 2>&1; done
done
julia source/pricing/final-table.jl $S/billa-300-hold4.jls $S/spar-300-hold4.jls $S/billa-300-hold1.jls $S/spar-300-hold1.jls $S/billa-300-tracking.jls $S/spar-300-tracking.jls $S/billa-300-tune26.jls $S/spar-300-tune26.jls $S/billa-300-tune52.jls $S/spar-300-tune52.jls $S/billa-300-tune104.jls $S/spar-300-tune104.jls > $D/final-tables-variants.txt 2>&1
echo queue done
