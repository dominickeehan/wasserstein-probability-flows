#!/bin/bash
# Remaining eligible Spar products (421) or a third sample of 300 Billa products, with the 4-week
# regular price.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
for f in $A/prices-billa-3*.jls; do LOOKBACK=4 julia source/pricing/screen-rival-price.jl $f 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; done
echo queue done
