#!/bin/bash
# Waits for the first queue, then runs the second Austrian samples.
cd "$(dirname "$0")/../.."
while pgrep -f "queue-rival.sh" > /dev/null; do sleep 20; done
run() { julia source/pricing/screen-rival-price.jl "$1" 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; }
A=temp/austria-prices
for f in $A/prices-billa-2aa.jls $A/prices-spar-2aa.jls $A/prices-billa-2ab.jls $A/prices-spar-2ab.jls $A/prices-billa-2ac.jls $A/prices-spar-2ac.jls; do run $f; done
echo queue done
