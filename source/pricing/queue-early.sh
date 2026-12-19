#!/bin/bash
# Products chosen on their price records before June 2019 (at least 10), 100 per chain, with the
# 4-week regular price.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
until grep -q "queue done" temp/bidding/out/log-queue-soft.txt; do sleep 20; done
for p in billa-eaa spar-eaa billa-eab spar-eab; do LOOKBACK=4 julia source/pricing/screen-rival-price.jl $A/prices-$p.jls 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; done
echo queue done
