#!/bin/bash
# After the matched pairs: the pairs with the regular price over 4 weeks, Billa with a pool of 52
# weeks, the pairs with the regular price over 26 weeks.
cd "$(dirname "$0")/../.."
while pgrep -f "bidding/queue-two.sh" > /dev/null; do sleep 20; done
A=temp/austria-prices
quiet() { grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; }
for p in aa ab ac; do NOMIN=1 LOOKBACK=4 julia source/pricing/screen-two-rivals.jl $A/pairs-billa-spar-$p.txt 104 4 2>&1 | quiet; done
for p in aa ab; do julia source/pricing/screen-rival-price.jl $A/prices-billa-$p.jls 52 4 2>&1 | quiet; done
for p in aa ab ac; do NOMIN=1 LOOKBACK=26 julia source/pricing/screen-two-rivals.jl $A/pairs-billa-spar-$p.txt 104 4 2>&1 | quiet; done
echo queue done
