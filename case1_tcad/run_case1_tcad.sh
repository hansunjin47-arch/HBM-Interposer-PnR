#!/bin/bash
# Case 1 placement -> routing -> metrics -> post-processing (fix7s), parameters of TABLE IV.
#
# Usage:
#   bash run_case1_tcad.sh <base|viafix> <seed> <out_dir> [base_csv pkg_csv]
#     base    original algorithm
#     viafix  via relocation fix (HBM_TOY_VIA_FIX=1, HBM_VIA_DIST_W=0.05); everything else identical to base
#     base_csv / pkg_csv
#       given     : synthetic Case 1-scale instance (HBM-Interposer-Benchmark), L2-L3 ground vias every 100 um
#       not given : placement/InputFiles/base_die_bump_250306.csv and pkg_bump_250306.csv (not included)
# Environment: PY (python executable, default "python"), HBM_GND_PITCH (synthetic only, default 100)
set -u
MODE=$1; SEED=$2; R=$(realpath -m "$3"); BASE_CSV=${4:-}; PKG_CSV=${5:-}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(dirname "$HERE"); PY=${PY:-python}
case $MODE in base) VF=0; DW=0;; viafix) VF=1; DW=0.05;; *) echo "mode must be base or viafix"; exit 1;; esac
V=${MODE}_s$SEED

mkdir -p "$R"
cp -r "$HERE/placement" "$HERE/routing" "$R/"
mkdir -p "$R/placement/OutputFiles" "$R/placement/pkl" "$R/routing/OutputFiles" "$R/routing/pkl"
if [ -n "$BASE_CSV" ]; then
  # accepts HBM-Interposer-Benchmark files (base_bump.csv: signal,group,x,y / pkg_bump_candidate.csv: pkg_id,x,y)
  # or files already in the input format (netname,group,tsv_x,tsv_y / netname,bump_x,bump_y)
  "$PY" - "$BASE_CSV" "$PKG_CSV" "$R/placement/InputFiles" <<'PYEOF'
import sys, os, pandas as pd
b, p, out = sys.argv[1:4]
b = pd.read_csv(b); p = pd.read_csv(p)
if 'signal' in b.columns:
    b = b.rename(columns={'signal': 'netname', 'x': 'tsv_x', 'y': 'tsv_y'})[['netname', 'group', 'tsv_x', 'tsv_y']]
    dummy = b['group'] == 'dummy'                 # non-signal bumps are 'NC' in the input format
    b.loc[dummy, ['netname', 'group']] = 'NC'
if 'pkg_id' in p.columns:
    p = pd.DataFrame({'netname': 'CAND', 'bump_x': p['x'], 'bump_y': p['y']})
b.to_csv(os.path.join(out, 'base_die_bump_250306.csv'), index=False)
p.to_csv(os.path.join(out, 'pkg_bump_250306.csv'), index=False)
PYEOF
  cp "$R/routing/functions_sub_gnd.py" "$R/routing/functions_sub.py"
  export HBM_GND_PITCH=${HBM_GND_PITCH:-100} HBM_TESTCASE="$R/placement/InputFiles/base_die_bump_250306.csv"
  BASE_UNIT=60
else
  [ -f "$R/placement/InputFiles/base_die_bump_250306.csv" ] || { echo "Case 1 input files not found in placement/InputFiles"; exit 1; }
  cp "$R/placement/InputFiles/base_die_bump_250306.csv" "$R/placement/InputFiles/pkg_bump_250306.csv" "$R/routing/"
  unset HBM_GND_PITCH HBM_TESTCASE
  BASE_UNIT=""
fi

# run version tag (and BASE grid unit for synthetic instances); TABLE IV values are already in the parameter files
(cd "$R/placement" && "$PY" - "$V" "$BASE_UNIT" <<'PYEOF'
import sys, pandas as pd
p = 'InputFiles/new_parameters.csv'; df = pd.read_csv(p, encoding='cp949', dtype=str)
df.loc[df['name'] == 'version', 'value'] = sys.argv[1]
if sys.argv[2]:
    df.loc[df['name'].isin(['BASE_x_unit', 'BASE_y_unit']), 'value'] = sys.argv[2]
df.to_csv(p, index=False, encoding='cp949')
PYEOF
)
(cd "$R/routing" && "$PY" - "$V" <<'PYEOF'
import sys
p = 'InputFiles/parameters.csv'; out = []
for l in open(p, encoding='cp949').read().splitlines():
    f = l.split(',')
    if len(f) > 2 and f[1] == 'version': f[2] = sys.argv[1]
    if len(f) > 2 and f[1] == 'result_file_dir': f[2] = f'../placement/new_result_data_s5_ver{sys.argv[1]}.csv'
    out.append(','.join(f))
open(p, 'w', encoding='cp949').write('\n'.join(out) + '\n')
PYEOF
)

export HBM_SEED=$SEED HBM_VIA_DIST_W=$DW HBM_TOY_VIA_FIX=$VF HBM_TOY_MIN_SEG=27.5,25,25,40 HBM_TOY_GRID=5 \
       HBM_NO_PLOT=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HBM_OUT_DIR="$R"
"$PY" "$HERE/tools/param_check.py" "$R" > "$R/param_check.txt" 2>&1
echo "$MODE seed $SEED start $(date '+%F %T')" > "$R/run_status.txt"
cd "$R/placement" && T0=$(date +%s) && "$PY" new_main.py > "$R/placement.log" 2>&1
echo "placement rc=$? sec=$(( $(date +%s)-T0 ))" >> "$R/run_status.txt"
[ -f "$R/placement/new_result_data_s5_ver$V.csv" ] || { echo "NO PLACEMENT" >> "$R/run_status.txt"; exit 1; }
cd "$R/routing" && T0=$(date +%s) && "$PY" main.py > "$R/routing.log" 2>&1
echo "routing rc=$? sec=$(( $(date +%s)-T0 ))" >> "$R/run_status.txt"
cp "$REPO/common/xp_metrics.py" "$R/routing/"
(cd "$R/routing" && "$PY" xp_metrics.py "$V" "$R/metrics_step14" 14 > "$R/metrics_step14.log" 2>&1)
T0=$(date +%s); (cd "$REPO/postprocess" && "$PY" -X utf8 fix7s_c1.py "$R" "$R/fix7s" > "$R/fix7s.log" 2>&1)
echo "fix7s rc=$? sec=$(( $(date +%s)-T0 ))" >> "$R/run_status.txt"
echo "done $(date '+%F %T')" >> "$R/run_status.txt"
