#!/bin/bash
# One line per case of report-rival-price.jl: mean score of every method. compact.sh RULE HORIZON FILE...
rule=$1; horizon=$2; shift 2
RULE=$rule HORIZON=$horizon julia source/pricing/report-rival-price.jl "$@" 2>&1 | grep -v -e Cardinal -e Copyright | awk '
/all files together/ {print; next}
/last [0-9]+ prices/ {print; next}
/weeks, (seller|buyer)/ {title = sprintf("%-6s %5s n=%-3s", $3, $5, $7); next}
/^ +last +regular/ && !shown {print "                         " $0; shown = 1; next}
/mean score/ {sub(/ +mean score +/, ""); print "  " title "  " $0; next}'
