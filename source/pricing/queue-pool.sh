#!/bin/bash
# After the 4-week regular price runs: pool of the last 52 weeks on the first samples of both
# chains, then Dominick's with one store's shelf prices, then a pool of 208 weeks on the first
# 50 products of each chain.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
S=temp/purchase-timing/data-store
until grep -q "queue done" temp/bidding/out/log-queue-look4-billa.txt && grep -q "queue done" temp/bidding/out/log-queue-look4-spar.txt; do sleep 20; done
run() { julia source/pricing/screen-rival-price.jl $1 $2 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; }
for p in billa-aa spar-oaa billa-ab spar-oab billa-ac spar-oac; do run $A/prices-$p.jls 52; done
for c in sdr cer bjc frj cig oat ber tti tna ptw lnd; do run $S/prices-store-$c.jls 104; done
for p in billa-aa spar-oaa; do run $A/prices-$p.jls 208; done
echo queue done
