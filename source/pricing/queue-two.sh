#!/bin/bash
# Waits for the second-sample queue, then runs the two-rival screen on the matched pairs.
cd "$(dirname "$0")/../.."
while pgrep -f "queue-rival.sh|queue-second.sh" > /dev/null; do sleep 20; done
for p in aa ab ac; do julia source/pricing/screen-two-rivals.jl temp/austria-prices/pairs-billa-spar-$p.txt 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; done
echo queue done
