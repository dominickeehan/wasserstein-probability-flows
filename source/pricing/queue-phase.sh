#!/bin/bash
# The two remaining phases of the four-weekly decision grid (first decision in week N + L + 1,
# so regular price look-backs of 6 and 7 weeks shift it by 2 and 3 weeks against the 4-week runs),
# on the first 100 products of each chain.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
for L in 6 7; do for p in billa-aa spar-oaa billa-ab spar-oab; do LOOKBACK=$L julia source/pricing/screen-rival-price.jl $A/prices-$p.jls 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; done; done
echo queue done
