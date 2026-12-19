#!/bin/bash
# Remaining eligible Billa products (1,216 in 25 files), every third file, 4-week regular price.
cd "$(dirname "$0")/../.."
A=temp/austria-prices
i=0
for f in $A/prices-billa-4*.jls; do
        if [ $((i % 3)) -eq 0 ]; then LOOKBACK=4 julia source/pricing/screen-rival-price.jl $f 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; fi
        i=$((i + 1))
done
echo queue done
