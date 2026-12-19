#!/bin/bash
# Final tables once the additional products are done: all 721 eligible Spar products and 600
# Billa products, 4-week regular price.
cd "$(dirname "$0")/../.."
D=temp/bidding/out; S=temp/bidding/dumps; A=temp/austria-prices
until grep -q "queue done" $D/log-queue-rest-spar.txt && grep -q "queue done" $D/log-queue-rest-billa.txt; do sleep 20; done
B=$(ls $D/rival-billa-aa-look4-N104-every4.jls $D/rival-billa-ab-look4-N104-every4.jls $D/rival-billa-ac-look4-N104-every4.jls $D/rival-billa-2a?-look4-N104-every4.jls $D/rival-billa-3a?-look4-N104-every4.jls)
P=$(ls $D/rival-spar-oa?-look4-N104-every4.jls $D/rival-spar-2oa?-look4-N104-every4.jls $D/rival-spar-3oa?-look4-N104-every4.jls)
B3=$(ls $D/rival-billa-3a?-look4-N104-every4.jls); P3=$(ls $D/rival-spar-3oa?-look4-N104-every4.jls)
DUMP=$S/billa-600.jls julia source/pricing/pooled-general.jl $B > /dev/null 2>&1
DUMP=$S/spar-721.jls julia source/pricing/pooled-general.jl $P > /dev/null 2>&1
DUMP=$S/billa-third-300.jls julia source/pricing/pooled-general.jl $B3 > /dev/null 2>&1
DUMP=$S/spar-rest-421.jls julia source/pricing/pooled-general.jl $P3 > /dev/null 2>&1
HORIZON=4 DUMP=$S/billa-600-hold4.jls julia source/pricing/pooled-general.jl $B > /dev/null 2>&1
HORIZON=4 DUMP=$S/spar-721-hold4.jls julia source/pricing/pooled-general.jl $P > /dev/null 2>&1
julia source/pricing/final-table.jl $S/billa-600.jls $S/spar-721.jls $S/billa-third-300.jls $S/spar-rest-421.jls $S/billa-600-hold4.jls $S/spar-721-hold4.jls > $D/final-tables-all-products.txt 2>&1
(julia source/pricing/time-clustered.jl $B; julia source/pricing/time-clustered.jl $P) > $D/summary-time-clustered-all-products.txt 2>&1
(for g in 0.5 0.7; do COST=$g SATURDAYS=$A/saturdays-billa.txt julia source/pricing/by-year.jl $B; COST=$g SATURDAYS=$A/saturdays-spar.txt julia source/pricing/by-year.jl $P; done) 2>&1 | sed -E 's/ \[ ?[0-9]+\]//g' > $D/summary-by-year-all-products.txt
(echo "=== per-product tuning, billa 600"; RULE=1 HORIZON=13 julia source/pricing/report-rival-price.jl $B 2>&1 | awk '/all files together/{f=1} f' | grep -v -e Cardinal -e Copyright; echo "=== per-product tuning, spar 721"; RULE=1 HORIZON=13 julia source/pricing/report-rival-price.jl $P 2>&1 | awk '/all files together/{f=1} f' | grep -v -e Cardinal -e Copyright) > $D/summary-per-product-tuning-all-products.txt
echo final done
