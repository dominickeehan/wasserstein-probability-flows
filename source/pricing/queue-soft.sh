#!/bin/bash
# Softened demand (2% and 5% price sensitivity) on the first 50 products of each chain.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
for S in 0.02 0.05; do for p in billa-aa spar-oaa; do SOFT=$S LOOKBACK=4 julia source/pricing/screen-rival-price-soft.jl $A/prices-$p.jls 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -3 | cut -c1-300; date "+  finished %H:%M"; done; done
echo queue done
