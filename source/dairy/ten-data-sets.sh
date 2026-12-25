#!/bin/bash
# Runs gdt-var-tuned-order.jl on the ten data sets of data/forecasting/ten-data-sets with the common setup,
# namely orders 1 and 2, logs or published values, λ lists set by rule and the guard. The look-ahead periods
# are those of ten-data-sets-memory.py. Saves temp/dairy/out-gdt-var-tuned-order-screen-NAME.jls for the
# ten-data-sets-table.jl script and each table in temp/dairy/ten-data-sets-NAME.txt. Names after the command
# run only those data sets. Run from the repository root:
#       source/dairy/ten-data-sets.sh [NAME ...]
mkdir -p temp/dairy
while read -r name lengths; do
        if [ $# -gt 0 ] && [[ " $* " != *" $name "* ]]; then continue; fi
        echo "$name, $lengths periods ahead"
        DATA=$name FOLDER=data/forecasting/ten-data-sets HORIZONS="$lengths" ORDERS="1 2" RANGES=rule GUARD=yes OUT=${PREFIX:-screen}-$name \
                julia -t ${THREADS:-16} source/dairy/gdt-var-tuned-order.jl < /dev/null > temp/dairy/ten-data-sets-$name.txt
done <<'END'
gdt-dairy 24 36 48
eu-pigs-monthly 12 18 24
wb-sugar-first 48 72 96
wb-grains-first 48 72 96
us-saving-rate-first 48 72 96
us-scrap-first 24 36 48
us-credit-spreads-first 24 36 48
us-housing-starts-first 24 36 48
us-capacity-use-first 24 36 48
wb-energy-first 48 72 96
END
