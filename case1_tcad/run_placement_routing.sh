#!/bin/bash
# Case 1: placement -> routing -> metrics -> post-processing (fix7s), parameters of TABLE IV.
#
# Usage: bash run_placement_routing.sh <base|viafix> <seed> <instance> <out_dir>
#   base       original algorithm
#   viafix     via relocation fix in the placement (HBM_TOY_VIA_FIX=1, HBM_VIA_DIST_W=0.05); everything else as base
#   instance   1-5  : synthetic instance in data/instance_case1_<N> (L2-L3 ground vias every 100 um)
#              real : real Case 1 data in placement/InputFiles (not included)
# Environment: PY (python executable, default "python")
set -u
MODE=$1; SEED=$2; INST=$3; mkdir -p "$4" && R=$(cd "$4" && pwd) || exit 1
case $MODE in base|viafix) ;; *) echo "mode must be base or viafix"; exit 1;; esac
source "$(dirname "$0")/_common.sh"
V=${MODE}_s$SEED

mkdir -p "$R"
cp -r "$HERE/placement" "$R/"
mkdir -p "$R/placement/OutputFiles" "$R/placement/pkl"
set_inputs "$R" "$INST" || exit 1
# run version tag, and the BASE grid unit of the synthetic instances; TABLE IV values are already in the parameter files
(cd "$R/placement" && "$PY" - "$V" "$INST" <<'PYEOF'
import sys, pandas as pd
p = 'InputFiles/new_parameters.csv'; df = pd.read_csv(p, encoding='cp949', dtype=str)
df.loc[df['name'] == 'version', 'value'] = sys.argv[1]
if sys.argv[2] != 'real':
    df.loc[df['name'].isin(['BASE_x_unit', 'BASE_y_unit']), 'value'] = '60'
df.to_csv(p, index=False, encoding='cp949')
PYEOF
)
printf 'mode=%s\nseed=%s\ninstance=%s\nversion=%s\n' "$MODE" "$SEED" "$INST" "$V" > "$R/run_info.txt"
set_env "$R" "$MODE" "$SEED" "$INST"
prepare_routing "$R" "$INST" "$V"
"$PY" "$HERE/tools/param_check.py" "$R" > "$R/param_check.txt" 2>&1
echo "$MODE seed $SEED instance $INST start $(date '+%F %T')" > "$R/run_status.txt"

cd "$R/placement" && T0=$(date +%s) && "$PY" new_main.py > "$R/placement.log" 2>&1
echo "placement rc=$? sec=$(( $(date +%s)-T0 ))" >> "$R/run_status.txt"
[ -f "$R/placement/new_result_data_s5_ver$V.csv" ] || { echo "NO PLACEMENT" >> "$R/run_status.txt"; exit 1; }
routing_and_post "$R" "$V"
