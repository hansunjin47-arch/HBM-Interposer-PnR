# Shared steps of run_placement_routing.sh and run_routing_only.sh (sourced, not run directly).
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); REPO=$(dirname "$HERE"); PY=${PY:-python}

# set_inputs <run_dir> <instance N or "real">: copy the input csv files into <run_dir>/placement/InputFiles
set_inputs() {
  local R=$1 INST=$2 D
  if [ "$INST" = real ]; then
    [ -f "$HERE/placement/InputFiles/base_die_bump_250306.csv" ] || { echo "real Case 1 data not found in placement/InputFiles"; return 1; }
    cp "$HERE/placement/InputFiles/base_die_bump_250306.csv" "$HERE/placement/InputFiles/pkg_bump_250306.csv" "$R/placement/InputFiles/"
  else
    D="$HERE/data/instance_case1_$INST"
    [ -d "$D" ] || { echo "instance not found: $D"; return 1; }
    cp "$D/base_die_bump_case1_$INST.csv" "$R/placement/InputFiles/base_die_bump_250306.csv"
    cp "$D/pkg_bump_case1_$INST.csv" "$R/placement/InputFiles/pkg_bump_250306.csv"
  fi
}

# set_env <run_dir> <mode> <seed> <instance>: environment of the run
set_env() {
  local R=$1 MODE=$2 SEED=$3 INST=$4 VF=0 DW=0
  [ "$MODE" = viafix ] && { VF=1; DW=0.05; }
  export HBM_SEED=$SEED HBM_VIA_DIST_W=$DW HBM_TOY_VIA_FIX=$VF HBM_TOY_MIN_SEG=27.5,25,25,40 HBM_TOY_GRID=5 \
         HBM_NO_PLOT=1 PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 HBM_OUT_DIR="$R"
  if [ "$INST" = real ]; then
    unset HBM_GND_PITCH HBM_TESTCASE
  else
    export HBM_GND_PITCH=${HBM_GND_PITCH:-100} HBM_TESTCASE="$R/placement/InputFiles/base_die_bump_250306.csv"
  fi
}

# prepare_routing <run_dir> <instance> <version>: routing code, input files and parameters.csv
prepare_routing() {
  local R=$1 INST=$2 V=$3
  cp -r "$HERE/routing" "$R/"
  mkdir -p "$R/routing/OutputFiles" "$R/routing/pkl"
  if [ "$INST" = real ]; then
    cp "$R/placement/InputFiles/base_die_bump_250306.csv" "$R/placement/InputFiles/pkg_bump_250306.csv" "$R/routing/"
  else
    cp "$R/routing/functions_sub_gnd.py" "$R/routing/functions_sub.py"
  fi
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
}

# routing_and_post <run_dir> <version>: routing -> metrics after routing -> post-processing (fix7s)
routing_and_post() {
  local R=$1 V=$2 T0
  cd "$R/routing" && T0=$(date +%s) && "$PY" main.py > "$R/routing.log" 2>&1
  echo "routing rc=$? sec=$(( $(date +%s)-T0 ))" >> "$R/run_status.txt"
  cp "$REPO/common/xp_metrics.py" "$R/routing/"
  (cd "$R/routing" && "$PY" xp_metrics.py "$V" "$R/metrics_step14" 14 > "$R/metrics_step14.log" 2>&1)
  T0=$(date +%s); (cd "$REPO/postprocess" && "$PY" -X utf8 fix7s_c1.py "$R" "$R/fix7s" > "$R/fix7s.log" 2>&1)
  echo "fix7s rc=$? sec=$(( $(date +%s)-T0 ))" >> "$R/run_status.txt"
  echo "done $(date '+%F %T')" >> "$R/run_status.txt"
}
