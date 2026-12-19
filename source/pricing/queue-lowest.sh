#!/bin/bash
# Single-rival screen on the lower of the Billa and Spar prices of each matched product, as if
# only the lowest price in the market were observed. Regular price over 4 weeks.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
until grep -q "queue done" temp/bidding/out/log-queue-early.txt; do sleep 20; done
for p in lowest-aa lowest-ab lowest-ac; do LOOKBACK=4 julia source/pricing/screen-rival-price.jl $A/prices-$p.jls 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; done
echo queue done
