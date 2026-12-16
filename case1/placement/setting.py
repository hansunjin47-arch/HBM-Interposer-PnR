import pandas as pd
import numpy as np
import copy
import ast
from sklearn.cluster import DBSCAN
from scipy.optimize import linear_sum_assignment
import math
import time
import random
random.seed(42)
from numba import njit
from numba import prange
import warnings
from numba.core.errors import NumbaPerformanceWarning

import gurobipy as gp
from gurobipy import GRB

warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)

OCT_CONST = 0.41421356

## Spec Parameters (generator input.yaml의 spec 블록 기준: d_via, d_micro, d_C4, delta)
# 기본값은 grid 4um tier(small/medium/large). case1(grid 5um)은 run 스크립트에서 SPEC_* 환경변수로 override
import os
VIA = float(os.environ.get('SPEC_VIA', 8))
BASE = float(os.environ.get('SPEC_BASE', 24))
PKG = float(os.environ.get('SPEC_PKG', 40))
LINE = float(os.environ.get('SPEC_LINE', 4))
SPACE = float(os.environ.get('SPEC_SPACE', 4))

V_V = VIA + SPACE
V_B = (VIA+BASE)/2 + SPACE
V_P = (VIA+PKG)/2 + SPACE