#!/bin/bash
# Regular price measured over 4, 26 and 52 weeks instead of 13, first Billa and Spar parts.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
for L in 26 52 4; do for c in billa spar; do
        LOOKBACK=$L julia source/pricing/screen-rival-price.jl $A/prices-$c-aa.jls 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"
done; done
echo queue done
