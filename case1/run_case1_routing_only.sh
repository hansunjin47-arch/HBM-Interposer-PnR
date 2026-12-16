#!/bin/bash
# Routing-only rerun of a Case 1 instance (placement result reused): bash run_case1_routing_only.sh N
# Uses <instance>/internal_params/routing_parameters.csv (tuning rows are kept by generate_routing_params.py).
set -e
N=$1
INSTANCE_NAME="instance_case1_${N}"
BASE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python}"
PARAMS_DIR="../../benchmark datasets/data/case1/${INSTANCE_NAME}/internal_params"
export LAYER_CAP_FROM_YAML=0
# heuristic skew target = TCAD TABLE III sigma (validator limit stays 10/10/5/15/10)
export SKEW_RATIOS=${SKEW_RATIOS:-1.05,1.05,1.05,1.10,1.10}
# routing runs independently of yaml sigma (user 11-13): no (1+sigma) on routing upper bound
export ROUTING_SIGMA_FREE=0
# thesis 4.2: routing upper bound R_max = 1.05 x placement group max (all groups)
export ROUTING_RMAX=${ROUTING_RMAX:-1.05}
export SPEC_UNIT=5 SPEC_VIA=20 SPEC_BASE=25 SPEC_PKG=50 SPEC_LINE=5 SPEC_SPACE=5

cd "$BASE/routing"
PARAM_CSV="$PARAMS_DIR/routing_parameters.csv"
"$PY" generate_routing_params.py "$INSTANCE_NAME"     "./InputFiles/case1/${INSTANCE_NAME}/base_die_bump_generator.csv"     "./InputFiles/case1/${INSTANCE_NAME}/pkg_bump_generator.csv"     "../4. 결과/case1/new_result_data_s5_ver${INSTANCE_NAME}.csv"     "$PARAM_CSV"
DIFFICULTY=case1 INSTANCE_NAME=$INSTANCE_NAME ROUTING_PARAM_FILE="$PARAM_CSV" "$PY" main.py
