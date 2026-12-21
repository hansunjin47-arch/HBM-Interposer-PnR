#!/bin/bash
# Case 1: routing -> metrics -> post-processing (fix7s) on the placement result of an earlier run.
#
# Usage: bash run_routing_only.sh <placement_run_dir> <out_dir> [seed]
#   placement_run_dir  output folder of run_placement_routing.sh (placement finished)
#   out_dir            new folder; the placement result and inputs are copied, the earlier run is not changed
#   seed               routing seed (default: the seed of the earlier run)
# The via relocation fix only changes the placement, so the routing is the same code for base and viafix.
# Environment: PY (python executable, default "python")
set -u
P=$(cd "$1" && pwd) || exit 1; mkdir -p "$2" && R=$(cd "$2" && pwd) || exit 1
source "$(dirname "$0")/_common.sh"
[ -f "$P/run_info.txt" ] || { echo "run_info.txt not found in $P"; exit 1; }
MODE=$(sed -n 's/^mode=//p' "$P/run_info.txt"); INST=$(sed -n 's/^instance=//p' "$P/run_info.txt")
V=$(sed -n 's/^version=//p' "$P/run_info.txt"); SEED=${3:-$(sed -n 's/^seed=//p' "$P/run_info.txt")}
[ -f "$P/placement/new_result_data_s5_ver$V.csv" ] || { echo "placement result not found in $P/placement"; exit 1; }

mkdir -p "$R/placement"
cp -r "$P/placement/InputFiles" "$R/placement/"
cp "$P/placement/new_result_data_s5_ver$V.csv" "$R/placement/"
cp "$P/run_info.txt" "$R/run_info.txt"; echo "routing_seed=$SEED" >> "$R/run_info.txt"; echo "placement_from=$P" >> "$R/run_info.txt"
set_env "$R" "$MODE" "$SEED" "$INST"
prepare_routing "$R" "$INST" "$V"
echo "routing only ($MODE placement, instance $INST) seed $SEED start $(date '+%F %T')" > "$R/run_status.txt"
routing_and_post "$R" "$V"
