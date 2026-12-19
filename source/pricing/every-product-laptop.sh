#!/bin/bash
# Runs every block of every-product-laptop-jobs.txt (made by every-product-laptop-jobs.jl) with
# every-product-fast.jl on this computer, PROCESSES blocks at a time (12 by default), and keeps the Mac
# awake until the last one ends. A block whose results file exists is skipped, so the script can be
# started again after a stop. Progress goes to temp/bidding/out/every-product-fast/log.txt. Run from the
# repository root:
#       source/pricing/every-product-laptop.sh [PROCESSES]
cd "$(dirname "$0")/../.." || exit 1
processes="${1:-12}"
mkdir -p temp/bidding/out/every-product-fast
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

caffeinate -i -w $$ &
xargs -P "$processes" -L 1 bash -c '
        chain=$0; first=$1; last=$2
        if [ -f "temp/bidding/out/every-product-fast/$chain-rows-$first-$last.jls" ]; then exit 0; fi
        julia --startup-file=no --threads=1 source/pricing/every-product-fast.jl "$chain" "$first:$last" rows >> temp/bidding/out/every-product-fast/log.txt 2>&1
' < temp/bidding/every-product-laptop-jobs.txt
echo "$(ls temp/bidding/out/every-product-fast/*-rows-*.jls | wc -l) of $(wc -l < temp/bidding/every-product-laptop-jobs.txt) blocks done"
