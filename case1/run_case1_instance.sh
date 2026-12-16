#!/bin/bash
set -e
N=$1
INSTANCE_NAME="instance_case1_${N}"
BASE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python}"
DATA_DIR="../../benchmark datasets/data/case1/${INSTANCE_NAME}"
PARAMS_DIR="${DATA_DIR}/internal_params"

# case1 spec (TABLE IV Case 1): delta=5, d_via=20, d_micro=25, d_C4=50, c_min=5
# Original-paper setting: per-group rho -> L1_max/L3_max approximation off, CSV constants used instead
export LAYER_CAP_FROM_YAML=0
# heuristic skew target = TCAD TABLE III sigma (validator limit stays 10/10/5/15/10)
export SKEW_RATIOS=${SKEW_RATIOS:-1.05,1.05,1.05,1.10,1.10}
# routing runs independently of yaml sigma (user 11-13): no (1+sigma) on routing upper bound
export ROUTING_SIGMA_FREE=0
# thesis 4.2: routing upper bound R_max = 1.05 x placement group max (all groups)
export ROUTING_RMAX=1.05
export SPEC_UNIT=5 SPEC_VIA=20 SPEC_BASE=25 SPEC_PKG=50 SPEC_LINE=5 SPEC_SPACE=5

mkdir -p "$BASE/placement/$PARAMS_DIR"

cd "$BASE/placement"
PLACEMENT_OVERRIDE="$PARAMS_DIR/placement_parameters.csv"
if [ -f "$PLACEMENT_OVERRIDE" ]; then
    DIFFICULTY=case1 INSTANCE_NAME=$INSTANCE_NAME PLACEMENT_PARAM_FILE="$PLACEMENT_OVERRIDE" "$PY" main.py
else
    DIFFICULTY=case1 INSTANCE_NAME=$INSTANCE_NAME "$PY" main.py
fi

cd "$BASE/routing"
"$PY" -c "
import generator_io
generator_io.write_generator_instance_csv(
    '../../benchmark datasets/data/case1/${INSTANCE_NAME}',
    './InputFiles/case1/${INSTANCE_NAME}'
)
"

PARAM_CSV="$PARAMS_DIR/routing_parameters.csv"
"$PY" generate_routing_params.py "$INSTANCE_NAME"     "./InputFiles/case1/${INSTANCE_NAME}/base_die_bump_generator.csv"     "./InputFiles/case1/${INSTANCE_NAME}/pkg_bump_generator.csv"     "../4. 결과/case1/new_result_data_s5_ver${INSTANCE_NAME}.csv"     "$PARAM_CSV"

DIFFICULTY=case1 INSTANCE_NAME=$INSTANCE_NAME ROUTING_PARAM_FILE="$PARAM_CSV" "$PY" main.py
