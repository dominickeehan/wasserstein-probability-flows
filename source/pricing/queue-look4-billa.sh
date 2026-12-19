#!/bin/bash
# Single-rival screen with the regular price over 4 weeks, every billa sample.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
for p in $PARTS; do LOOKBACK=4 julia source/pricing/screen-rival-price.jl $A/prices-billa-$p.jls 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; done
echo queue done
