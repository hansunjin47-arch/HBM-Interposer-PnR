import pandas as pd
import numpy as np
import copy
import ast
from sklearn.cluster import DBSCAN
from scipy.optimize import linear_sum_assignment
import math
import time
import random
import xp  # [revision] seed / overrides / timers
from xp import SEED
xp.seed_all()
from numba import njit
from numba import prange
import warnings
from numba.core.errors import NumbaPerformanceWarning

import gurobipy as gp
from gurobipy import GRB

warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)

OCT_CONST = 0.41421356

EPS = 1e-4

## Spec Parameters
UNIT = 4
VIA = 8
BASE = 24
PKG = 40
LINE = 4
SPACE = 4

V_V = VIA + SPACE
V_B = (VIA+BASE)/2 + SPACE
V_P = (VIA+PKG)/2 + SPACE

# [revision] HBM_OVERRIDES 의 'place_setting' 항목으로 전역 파라미터 덮어쓰기
xp.apply_overrides(globals(), 'place_setting')
