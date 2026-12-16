from line_profiler import LineProfiler
import os
import yaml
import pickle
import pandas as pd
import numpy as np
import time as time
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
from numba import njit, prange
import heapq, math, random, copy
import gurobipy as gp
from gurobipy import GRB
import gc
import itertools
from collections import defaultdict
random.seed(42)
 
import warnings
from numba.core.errors import NumbaPendingDeprecationWarning
warnings.simplefilter(action='ignore', category=pd.errors.SettingWithCopyWarning)
warnings.filterwarnings("ignore", category=NumbaPendingDeprecationWarning)

heappop  = heapq.heappop
heappush = heapq.heappush

## Difficulty Switch (이 한 줄만 바꾸면 출력경로/파라미터파일이 다 같이 바뀜)
DIFFICULTY = os.environ.get('DIFFICULTY', 'high')  # 'easy' | 'medium' | 'high'
ROUTING_PARAM_FILE = os.environ.get('ROUTING_PARAM_FILE', f'./InputFiles/routing_parameters_{DIFFICULTY}.csv')

## Iteration/A* 튜닝 파라미터 (instance별 override 가능 - routing_parameters.csv에 같은 이름의 행이 있으면 그 값을 쓰고, 없으면 기본값 사용)
def _load_routing_tuning_params(param_file, defaults):
    if not os.path.exists(param_file):
        return dict(defaults)
    param_table = pd.read_csv(param_file, encoding="cp949")
    param_dict = dict(zip(param_table['name'], param_table['value']))
    out = dict(defaults)
    for key, default_value in defaults.items():
        if key in param_dict and pd.notna(param_dict[key]):
            out[key] = type(default_value)(param_dict[key])
    return out

_ROUTING_TUNING_DEFAULTS = {
    'ITER2': 10,
    'T_PENALTY': 0.1,
    'H_COST': 0.9,
    'DETOUR': 30,
    'NO_ROUTING': 500,
    'LAYER_DETOUR_LENGTH_1': 3, 'LAYER_DETOUR_RATIO_1': 0.5,
    'LAYER_DETOUR_LENGTH_2': 3, 'LAYER_DETOUR_RATIO_2': 1.0,
    'LAYER_DETOUR_LENGTH_3': 1, 'LAYER_DETOUR_RATIO_3': 0.5,
    'LAYER_DETOUR_LENGTH_4': 3, 'LAYER_DETOUR_RATIO_4': 1.0,
}
_routing_tuning = _load_routing_tuning_params(ROUTING_PARAM_FILE, _ROUTING_TUNING_DEFAULTS)

## Grid Setting Parameters
# 기본값은 grid 4um tier(small/medium/large). case1(grid 5um)은 run 스크립트에서 SPEC_* 환경변수로 override
UNIT = int(os.environ.get('SPEC_UNIT', 4))
GAP = 3 # 3W

## Spec Parameters (generator input.yaml의 spec 블록 기준: d_via, d_micro, d_C4, delta)
VIA = float(os.environ.get('SPEC_VIA', 8))/UNIT
BASE = float(os.environ.get('SPEC_BASE', 24))/UNIT
PKG = float(os.environ.get('SPEC_PKG', 40))/UNIT
LINE = float(os.environ.get('SPEC_LINE', 4))/UNIT
SPACE = float(os.environ.get('SPEC_SPACE', 4))/UNIT

V_V = VIA + SPACE
V_B = (VIA+BASE)/2 + SPACE
V_P = (VIA+PKG)/2 + SPACE
V_L = (VIA+LINE)/2 + SPACE
B_L = (BASE+LINE)/2 + SPACE
P_L = (PKG+LINE)/2 + SPACE
L_L = (LINE+LINE)/2 + GAP * SPACE

r = math.ceil(VIA/2)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
V_circle_template = x_rel**2 + y_rel**2 < (VIA/2)**2

r = math.ceil(BASE/2)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
B_circle_template = x_rel**2 + y_rel**2 < (BASE/2)**2

r = math.ceil(PKG/2)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
P_circle_template = x_rel**2 + y_rel**2 < (PKG/2)**2

r = math.ceil(V_V)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
V_V_circle_template = x_rel**2 + y_rel**2 < V_V**2

r = math.ceil(V_B)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
V_B_circle_template = x_rel**2 + y_rel**2 < V_B**2

r = math.ceil(V_P)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
V_P_circle_template = x_rel**2 + y_rel**2 < V_P**2

r = math.ceil(V_L)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
V_L_circle_template = x_rel**2 + y_rel**2 < V_L**2

r = math.ceil(B_L)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
B_L_circle_template = x_rel**2 + y_rel**2 < B_L**2

r = math.ceil(P_L)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
P_L_circle_template = x_rel**2 + y_rel**2 < P_L**2

r = math.ceil(L_L)
x_rel, y_rel = np.ogrid[-r:r+1, -r:r+1]
L_L_circle_template = x_rel**2 + y_rel**2 < L_L**2

## Iteration Parameters
ITER2 = _routing_tuning['ITER2']

## A* Parameters
# G = g + T_PENALTY * t
# F = G + H_COST * h
T_PENALTY = _routing_tuning['T_PENALTY'] # 턴 패널티
H_COST = _routing_tuning['H_COST'] # 예상 거리 가중치

DETOUR = _routing_tuning['DETOUR']
NO_ROUTING = _routing_tuning['NO_ROUTING']

LAYER_DETOUR_LENGTH_1, LAYER_DETOUR_RATIO_1 = _routing_tuning['LAYER_DETOUR_LENGTH_1'], _routing_tuning['LAYER_DETOUR_RATIO_1']
LAYER_DETOUR_LENGTH_2, LAYER_DETOUR_RATIO_2 = _routing_tuning['LAYER_DETOUR_LENGTH_2'], _routing_tuning['LAYER_DETOUR_RATIO_2']
LAYER_DETOUR_LENGTH_3, LAYER_DETOUR_RATIO_3 = _routing_tuning['LAYER_DETOUR_LENGTH_3'], _routing_tuning['LAYER_DETOUR_RATIO_3']
LAYER_DETOUR_LENGTH_4, LAYER_DETOUR_RATIO_4 = _routing_tuning['LAYER_DETOUR_LENGTH_4'], _routing_tuning['LAYER_DETOUR_RATIO_4']

## Routing Parameters
INF = 10**9
SQRT2 = math.sqrt(2)
SQRT2_m = SQRT2 - 1
DIRS_START = ((0, 1, 1.0), (0, -1, 1.0), (-1, 0, 1.0), (1, 0, 1.0), (1, 1, SQRT2), (1, -1, SQRT2), (-1, -1, SQRT2), (-1, 1, SQRT2),)
AFTER = {
    (0, 0): DIRS_START,
    (0, 1):  ((0, 1, 1.0), (1, 1, SQRT2), (-1, 1, SQRT2)),
    (0,-1):  ((0,-1, 1.0), (1,-1, SQRT2), (-1,-1, SQRT2)),
    (1, 0):  ((1, 0, 1.0), (1, 1, SQRT2), ( 1,-1, SQRT2)),
    (-1,0):  ((-1,0, 1.0), (-1,1, SQRT2), (-1,-1,SQRT2)),
    (1, 1):  ((1, 1, SQRT2), (1, 0, 1.0), (0, 1, 1.0)),
    (1,-1):  ((1,-1, SQRT2), (1, 0, 1.0), (0,-1, 1.0)),
    (-1,-1): ((-1,-1,SQRT2), (-1,0, 1.0), (0,-1, 1.0)),
    (-1,1):  ((-1,1, SQRT2), (-1,0, 1.0), (0, 1, 1.0)),
}

## Output Directory (난이도별 결과 저장 위치, 파일명에 version이 들어가서 instance별로 안 겹침)
OUTPUT_DIR = f'../4. 결과/{DIFFICULTY}'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}/pkl', exist_ok=True)
os.makedirs(f'{OUTPUT_DIR}/OutputFiles', exist_ok=True)

## sigma -> cri_dist1 multiplier (정적 1회 계산, 배치쪽 skew_ratio_gN = 1+sigma_gN 과 동일한 공식)
# input_{DIFFICULTY}{N}.yaml의 routing.sigma를 읽어서 그룹별 (1+sigma_gN) multiplier를 만든다.
# sigma가 null(무제약)인 그룹은 충분히 큰 값(=거의 무제약)을 사용한다.
UNCONSTRAINED_SIGMA_MULTIPLIER = 1000.0

_INSTANCE_NAMES = {'small': 'instance_small_1', 'medium': 'instance_medium_1', 'large': 'instance_large_1',
                   'high': 'instance_high_1', 'case1': 'instance_case1_1'}  # high→large 폴더 rename 완료 전 임시 유지
INSTANCE_NAME = os.environ.get('INSTANCE_NAME') or _INSTANCE_NAMES.get(DIFFICULTY, f'instance_{DIFFICULTY}_1')  # 같은 tier의 여러 instance를 병렬 실행할 때 override

def _load_sigma_multiplier(difficulty, instance_name):
    instance_num = instance_name.rsplit('_', 1)[-1]
    yaml_path = f'../../benchmark datasets/data/{difficulty}/{instance_name}/input_{difficulty}_{instance_num}.yaml'
    with open(yaml_path, 'r', encoding='utf-8', errors='replace') as f:
        raw = yaml.safe_load(f)
    sigma_cfg = dict((raw.get('routing', {}) or {}).get('sigma', {}) or {})
    multiplier = {}
    for gi in range(1, 6):
        sigma_g = sigma_cfg.get(f'G{gi}')
        multiplier[f'group{gi}'] = (1.0 + sigma_g) if sigma_g is not None else UNCONSTRAINED_SIGMA_MULTIPLIER
    return multiplier, sigma_cfg

SIGMA_MULTIPLIER, _sigma_cfg = _load_sigma_multiplier(DIFFICULTY, INSTANCE_NAME)
# SKEW_RATIOS="r1,r2,r3,r4,r5" 이면 yaml 대신 지정값 사용 (배치쪽과 동일)
if os.environ.get('SKEW_RATIOS'):
    SIGMA_MULTIPLIER = {f'group{gi}': float(v) for gi, v in enumerate(os.environ['SKEW_RATIOS'].split(','), 1)}
    _sigma_cfg = 'SKEW_RATIOS env'
# ROUTING_RMAX=r 이면 라우팅 상한 = 배치 그룹 최대 * r (모든 그룹 공통; 학위논문 4.2절 R_max = 1.05)
if os.environ.get('ROUTING_RMAX'):
    SIGMA_MULTIPLIER = {f'group{gi}': float(os.environ['ROUTING_RMAX']) for gi in range(1, 6)}
    _sigma_cfg = 'ROUTING_RMAX ' + os.environ['ROUTING_RMAX']
# ROUTING_SIGMA_FREE=1 이면 라우팅 길이 상한에 sigma를 곱하지 않음 (라우팅을 yaml/sigma와 독립적으로 실행: cri_dist1 = 배치 그룹 최대길이)
if os.environ.get('ROUTING_SIGMA_FREE') == '1':
    SIGMA_MULTIPLIER = {f'group{gi}': 1.0 for gi in range(1, 6)}
    _sigma_cfg = 'ROUTING_SIGMA_FREE (multiplier 1.0)'
print(f"[yaml 연계] SIGMA_MULTIPLIER = {SIGMA_MULTIPLIER} (sigma={_sigma_cfg})")