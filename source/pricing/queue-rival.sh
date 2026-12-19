#!/bin/bash
# Runs the rival price screen on the Austrian samples and the Dominick's categories in turn.
cd "$(dirname "$0")/../.."
run() { julia source/pricing/screen-rival-price.jl "$1" 104 4 2>&1 | grep -v -e Cardinal -e Copyright | grep -v "^ *\[\|^ *@ \|Warning\|clusterserialize" | tail -1 | cut -c1-200; date "+  finished %H:%M"; }
A=temp/austria-prices; D=temp/purchase-timing/data
for f in $D/prices-sdr.jls $A/prices-billa-aa.jls $A/prices-spar-aa.jls $D/prices-frj.jls $D/prices-bjc.jls $D/prices-cer.jls $A/prices-billa-ab.jls $A/prices-spar-ab.jls $D/prices-ber.jls $D/prices-tti.jls $D/prices-ptw.jls $D/prices-cig.jls $D/prices-oat.jls $D/prices-tna.jls $D/prices-lnd.jls $A/prices-billa-ac.jls $A/prices-spar-ac.jls; do run $f; done
echo queue done
