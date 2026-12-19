#!/bin/bash
# Final Billa tables once every eligible product (1,816) is done, 4-week regular price.
cd "$(dirname "$0")/../.."
D=temp/bidding/out; S=temp/bidding/dumps; A=temp/austria-prices
until grep -q "queue done" $D/log-queue-billa-rest-0.txt && grep -q "queue done" $D/log-queue-billa-rest-1.txt && grep -q "queue done" $D/log-queue-billa-rest-2.txt; do sleep 20; done
B=$(ls $D/rival-billa-aa-look4-N104-every4.jls $D/rival-billa-ab-look4-N104-every4.jls $D/rival-billa-ac-look4-N104-every4.jls $D/rival-billa-2a?-look4-N104-every4.jls $D/rival-billa-3a?-look4-N104-every4.jls $D/rival-billa-4??-look4-N104-every4.jls)
B4=$(ls $D/rival-billa-4??-look4-N104-every4.jls)
echo $(echo $B | wc -w) files
DUMP=$S/billa-1816.jls julia source/pricing/pooled-general.jl $B > /dev/null 2>&1
DUMP=$S/billa-rest-1216.jls julia source/pricing/pooled-general.jl $B4 > /dev/null 2>&1
HORIZON=4 DUMP=$S/billa-1816-hold4.jls julia source/pricing/pooled-general.jl $B > /dev/null 2>&1
julia source/pricing/final-table.jl $S/billa-1816.jls $S/billa-rest-1216.jls $S/billa-1816-hold4.jls > $D/final-tables-billa-all.txt 2>&1
julia source/pricing/time-clustered.jl $B > $D/summary-time-clustered-billa-all.txt 2>&1
(for g in 0.5 0.7; do COST=$g SATURDAYS=$A/saturdays-billa.txt julia source/pricing/by-year.jl $B; done) 2>&1 | sed -E 's/ \[ ?[0-9]+\]//g' > $D/summary-by-year-billa-all.txt
(echo "=== per-product tuning, billa 1816"; RULE=1 HORIZON=13 julia source/pricing/report-rival-price.jl $B 2>&1 | awk '/all files together/{f=1} f' | grep -v -e Cardinal -e Copyright) > $D/summary-per-product-tuning-billa-all.txt
echo final done
