from line_profiler import LineProfiler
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
# np_seed_42 -> xp.seed_all() 에서 처리
import xp  # [revision] seed / overrides / timers
from xp import SEED
xp.seed_all()
 
import warnings
from numba.core.errors import NumbaPendingDeprecationWarning
warnings.simplefilter(action='ignore', category=pd.errors.SettingWithCopyWarning)
warnings.filterwarnings("ignore", category=NumbaPendingDeprecationWarning)

heappop  = heapq.heappop
heappush = heapq.heappush

## Grid Setting Parameters
UNIT = 4
GAP = 1 # 1W

## Spec Parameters
VIA = 8/UNIT
BASE = 24/UNIT
PKG = 40/UNIT
LINE = 4/UNIT
SPACE = 4/UNIT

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
ITER2 = 10

## A* Parameters
# G = g + T_PENALTY * t
# F = G + H_COST * h 
T_PENALTY = 0.1#0.1 # 턴 패널티
H_COST = 0.9 # 예상 거리 가중치

DETOUR = 10
NO_ROUTING = 500

LAYER_DETOUR_LENGTH_1, LAYER_DETOUR_RATIO_1 = 1, 0.25
LAYER_DETOUR_LENGTH_2, LAYER_DETOUR_RATIO_2 = 1, 0.25
LAYER_DETOUR_LENGTH_3, LAYER_DETOUR_RATIO_3 = 1, 0.25
LAYER_DETOUR_LENGTH_4, LAYER_DETOUR_RATIO_4 = 1, 1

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

## [revision] LNS 반복 파라미터 (기존 코드의 기본값과 동일: 1500 / 100 / 10)
MIRP_MAX_ITER = 1500   # I_MIRP_max (LNS re-routing, LNS+LAG)
MIRP_STOP = 100        # I_MIRP_stop
PR_MAX_STALL = 20       # [revision] partial routing(마지막 층) 재시도에서 개선 없이 반복할 최대 횟수
PR_TIME_LIMIT = 1800    # [revision] partial routing(마지막 층) 재시도 최대 시간(초). 초과 시 미연결 신호를 남기고 종료
N_RR = 10              # N_rr (randomized re-routing trials)

## [revision] numpy 1.25+ 에서 "배열 == []" 비교가 오류를 내므로 길이로 판단 (리스트일 때 결과는 기존과 동일)
def is_empty_seq(x):
    return (x is not None) and len(x) == 0

# [revision] HBM_OVERRIDES 의 'route' 항목으로 전역 파라미터 덮어쓰기
xp.apply_overrides(globals(), 'route')
