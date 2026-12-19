#!/bin/bash
# Waits for the look-back queue, then prices against the cheapest of three comparable products.
cd "$(dirname "$0")/../.."
while pgrep -f "queue-look.sh" > /dev/null; do sleep 20; done
for f in groups-billa-3-aa groups-spar-3-aa groups-billa-3-ab groups-spar-3-ab; do julia source/pricing/screen-two-rivals.jl temp/austria-prices/$f.txt 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; done
echo queue done
