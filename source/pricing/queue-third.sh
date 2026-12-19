#!/bin/bash
# Last Billa part of the second sample, then both Spar samples on observed weeks only.
cd "$(dirname "$0")/../.."
run() { julia source/pricing/screen-rival-price.jl "$1" 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; }
A=temp/austria-prices
for f in spar-oaa billa-2ac spar-oab spar-oac spar-2oaa spar-2oab spar-2oac; do run $A/prices-$f.jls; done
echo queue done
