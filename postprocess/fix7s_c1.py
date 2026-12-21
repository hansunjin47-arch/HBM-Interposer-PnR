# [2026-12-20 fix7s] 논문 IV-B-6 (L4 Completion with Updated Length Bounds) 에 맞춘 후처리 = fix_l4v_c1.py(fix4 + Case 1 sigma) + 아래 [7s] 한 단계만.
#   논문 마지막 문장: "via relocation during routing may shorten some paths and cause the deviation of a group to exceed sigma_g;
#                     the same lengthening is applied to such groups to correct the deviation."
#   [7s] L4 연결 처리(fix4) 뒤 Dev > sigma-1 인 그룹마다: 목표보다 짧은 신호를 짧은 순서로 fix4 의 lengthen() (기본 인자 그대로) 으로 늘리는
#        바퀴를 반복 (실패한 신호는 그 바퀴에서 건너뜀, 한 바퀴 동안 하나도 못 늘리면 멈춤). 목표 = (그룹 최대 TW + 2 um)/sigma (fix4 raise_group_min 과 같은 여유 2 um). 한 번에 늘리는 양은 fix4 의 길이 구간
#        (다른 신호 최소 TW x sigma) 안에서 요청 (구간 끝에서 A* 가 경로를 찾을 수 있게 폭 min(10 um, 0.3(sigma-1)TW) 을 남김).
#        (fix4 lengthen() 과 같이 L1/L3 300 um 제한은 검사하지 않음 -> 결과 표에 위반 수를 따로 셈)
#   FIX_DEV=0 이면 fix_l4v_c1 과 같음.
# [2026-12-19 Case 1 port] fix_l4v.py(Case 2-5 fix4) 사본. Case 1 에서도 길이 구간을 논문 TABLE IV sigma(1.05,1.05,1.05,1.10,1.10)로 계산하고
#   그룹 최소 길이 올리기(raise_group_min)도 사용. FIX_C1_SIGMA=0 이면 원래 fix_l4v 의 Case 1 처리(라우팅 한도 cri_dist)와 같음.
# [revision 2026-11-16] 미연결 신호 후처리 (1안): sigma 길이 한도 + 주변 신호 L4 재라우팅 (rip-up & reroute)
#   - 라우팅이 끝난 상태(step14 pkl)에서 L4 가 비어 있는 신호만 대상. 배치와 L1~L3 은 그대로.
#   - 길이 한도: 라우팅 코드 내부값(배치 최대 길이 x1.01) 대신 논문 사양 sigma (group1 1.05, group2 1.10, group3 1.20)
#     -> 그룹 안 라우팅 완료 신호들의 TW(중심간 - 32 um) 의 max/min <= sigma 를 지키는 L4 길이 구간을 매번 다시 계산
#   - 1) 현재 상태에서 L4 A*  2) 실패하면 다른 신호 L4 경로를 무시한 경로를 구해, 그 경로와 겹치는 신호(희생 신호)의 L4 를
#        걷어내고 실패 신호를 먼저 연결한 뒤 희생 신호를 각자의 sigma 구간 안에서 다시 연결. 하나라도 실패하면 되돌리고
#        순서를 바꿔 재시도, 그래도 안 되면 희생 신호의 충돌 신호까지 넓혀 재시도(최대 depth 2).
#   - 원래 실행 폴더는 읽기만 한다. 결과는 <out_dir>/routing/pkl/signals_<ver>_step15.pkl 과 metrics.json(common/xp_metrics.py)
# 사용: python fix_l4v.py <run_dir> <out_dir>
# [2026-11-17 fix_l4v] fix_l4.py 복사본 + 수정 1곳: via3 를 옮길 때 같은 신호의 via2 와 중심 거리 >= V_V (via 지름 + 간격) 유지.
#   (배치 코드 new_function.py 규칙: via1-via2, via2-via3 는 자기 신호 포함 V_V 이상. 원래 라우팅의 via 마스크는 다른 신호 via 만 막음)
import os, sys, json, math, copy, heapq, random, shutil, time, glob, subprocess
import numpy as np

run_dir, out_dir = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rt = os.path.join(run_dir, 'routing')
os.makedirs(out_dir, exist_ok=True)
os.environ['HBM_OUT_DIR'] = os.path.join(out_dir, '_xp')
os.chdir(rt)
sys.path.insert(0, rt)
import functions_sub as fs  # noqa: E402
import pickle  # noqa: E402

SIGMA = {'group1': 1.05, 'group2': 1.10, 'group3': 1.20}
C1_SIGMA = os.environ.get('FIX_C1_SIGMA', '1') == '1'
UNIT = fs.UNIT
TP = float(fs.T_PENALTY)
PAD = (fs.BASE + fs.PKG) * UNIT / 2          # 32 um
S2 = math.sqrt(2)
random.seed(0)
MAX_ROUNDS = int(os.environ.get('FIX_MAX_ROUNDS', '15'))
USE_VIA3 = os.environ.get('FIX_VIA3', '1') == '1'
USE_LEN = os.environ.get('FIX_LEN', '1') == '1'

out = fs.preprocessing('./InputFiles/parameters.csv')
version = out[1]
case1 = len(out) == 10
if case1:
    SIGMA = {'group1': 1.05, 'group2': 1.05, 'group3': 1.05, 'group4': 1.10, 'group5': 1.10}
pkg_cand = out[3] if case1 else None
x_gridline, y_gridline, x_min, y_min = out[-5], out[-4], out[-3], out[-2]
N, M = len(x_gridline), len(y_gridline)
with open(f'./pkl/signals_{version}_step14.pkl', 'rb') as f:
    signals = pickle.load(f)
with open(f'./pkl/result_{version}_step14.pkl', 'rb') as f:
    result_data = pickle.load(f)

def route_len(r):
    if len(r) < 2:
        return 0.0
    a = np.asarray(r, dtype=float)
    d = np.abs(a[1:] - a[:-1])
    return float(np.where((d[:, 0] > 0) & (d[:, 1] > 0), S2 * UNIT, UNIT).sum())

def routed4(s):
    return len(s.layer_routes[3]) >= 2 or (len(s.layer_routes[3]) == 1 and tuple(s.via_coords[3]) == tuple(s.via_coords[4]))

FROZEN = None  # free_l34 에서 다른 신호 경로를 잠시 지울 때 그룹 TW 를 고정

def complete(s):
    return routed4(s) and all(len(s.layer_routes[l]) >= 1 for l in range(3))

def tw(s, l4=None):
    return sum(route_len(s.layer_routes[l]) for l in range(3)) + (route_len(s.layer_routes[3]) if l4 is None else l4) - PAD

def window(key):
    """신호 key 의 L4 길이 허용 구간 [lo, hi] (um). 같은 그룹의 다른 완료 신호 TW 기준."""
    s = signals[key]
    up = sum(route_len(s.layer_routes[l]) for l in range(3))
    if case1 and not C1_SIGMA:  # Case 1(현업 데이터)은 별도 sigma 사양이 없어 라우팅 코드의 원래 한도(배치 최대 x1.05, 배치 최소)를 그대로 사용
        return s.cri_dist2 * UNIT - up, s.cri_dist1 * UNIT - up
    tws = [FROZEN[k] for k, o in signals.items() if k != key and o.group == s.group and k in FROZEN] if FROZEN is not None else [tw(o) for k, o in signals.items() if k != key and o.group == s.group and complete(o)]
    sg = SIGMA[s.group]
    return max(tws) / sg + PAD - up, min(tws) * sg + PAD - up

def gidx(p):
    return int((p[0] - x_min) // UNIT), int((p[1] - y_min) // UNIT)

def mask_for(key, sigs=None):
    sigs = signals if sigs is None else sigs
    if case1:
        return fs.layer4_masking_single(sigs, key, N, M, x_min, y_min, pkg_cand)
    return fs.layer4_masking_single(sigs, key, N, M, x_min, y_min)

DIRS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0), (1, 1, S2), (1, -1, S2), (-1, 1, S2), (-1, -1, S2)]

def oct_h(x, y, ex, ey):
    dx, dy = abs(x - ex), abs(y - ey)
    return max(dx, dy) + (S2 - 1) * min(dx, dy)

def astar(mask, s, e, hi_cells, lo_cells=0.0):
    """턴 패널티 A* 를 먼저 시도하고, 길이 한도가 빡빡해 못 찾으면 순수 길이 A*(턴 패널티 0)로 다시 시도."""
    r = _astar(mask, s, e, hi_cells, lo_cells, TP)
    if r is None and TP > 0:
        r = _astar(mask, s, e, hi_cells, lo_cells, 0.0)
    return r

def _astar(mask, s, e, hi_cells, lo_cells, tp):
    """s -> e, 길이(격자) <= hi_cells, 비용 = 길이 + tp*턴. 길이 >= lo_cells 도 만족해야 함. 경로(격자 인덱스 리스트) 또는 None."""
    slack = max(0.0, hi_cells - oct_h(*s, *e))
    mg = int(slack / 2) + 4
    x0, x1 = max(0, min(s[0], e[0]) - mg), min(N, max(s[0], e[0]) + mg + 1)
    y0, y1 = max(0, min(s[1], e[1]) - mg), min(M, max(s[1], e[1]) + mg + 1)
    blk = (mask[x0:x1, y0:y1] < 0).copy()
    sx, sy, ex, ey = s[0] - x0, s[1] - y0, e[0] - x0, e[1] - y0
    blk[sx, sy] = blk[ex, ey] = False
    W, H = blk.shape
    best = {}
    prev = {}
    st = (sx, sy, 0, 0)
    best[st] = 0.0
    q = [(oct_h(sx, sy, ex, ey), 0.0, 0.0, st)]
    while q:
        f, g, d, u = heapq.heappop(q)
        if g > best.get(u, 1e18):
            continue
        x, y, pdx, pdy = u
        if x == ex and y == ey:
            if d + 1e-9 < lo_cells:
                continue
            path = [(x + x0, y + y0)]
            while u != st:
                u = prev[u]
                path.append((u[0] + x0, u[1] + y0))
            return path[::-1], d
        for dx, dy, c in DIRS:
            nx, ny = x + dx, y + dy
            if not (0 <= nx < W and 0 <= ny < H) or blk[nx, ny]:
                continue
            nd = d + c
            h = oct_h(nx, ny, ex, ey)
            if nd + h > hi_cells + 1e-9:
                continue
            ng = g + c + (tp if (pdx, pdy) not in ((0, 0), (dx, dy)) else 0.0)
            v = (nx, ny, dx, dy)
            if ng < best.get(v, 1e18):
                best[v] = ng
                prev[v] = u
                heapq.heappush(q, (ng + 0.9 * h, ng, nd, v))
    return None

def to_coords(path):
    return np.array([[x * UNIT + x_min, y * UNIT + y_min] for x, y in path], dtype=np.float64)

from scipy.spatial import cKDTree  # noqa: E402
SPACE_UM = fs.L_L * UNIT     # common/xp_metrics.py 의 DRC 기준과 같음 (Case 2~5: 8 um, Case 1: 3W 20 um)
_name = {k: s.netname for k, s in signals.items()}
ORIG_BAD = set()             # 원래 결과에 이미 있던 위반 쌍은 허용 (새로 만드는 위반만 막음)
_dp = os.path.join(run_dir, 'drc_pairs.csv')
if os.path.exists(_dp):
    import pandas as _pd
    for r in _pd.read_csv(_dp).itertuples():
        ORIG_BAD.add((int(r.layer) - 1, frozenset((str(r.net_a), str(r.net_b)))))

def _dense(route, n=9):
    r = np.asarray(route, dtype=np.float64)
    if len(r) < 2:
        return r
    t = np.linspace(0.0, 1.0, n)
    return (r[:-1, None, :] + (r[1:, None, :] - r[:-1, None, :]) * t[None, :, None]).reshape(-1, 2)

def drc_new(key, layers, tol=0.5):
    """key 의 layers 경로가 다른 신호와 새 간격 위반/교차를 만들지 않으면 True (xp_metrics 와 같은 기준)."""
    for l in layers:
        r = signals[key].layer_routes[l]
        if len(r) < 2:
            continue
        D = _dense(r)
        lo_b, hi_b = D.min(0) - SPACE_UM - 2 * UNIT, D.max(0) + SPACE_UM + 2 * UNIT
        tree = cKDTree(D)
        for k, o in signals.items():
            if k == key or len(o.layer_routes[l]) < 2:
                continue
            v = np.asarray(o.layer_routes[l], dtype=np.float64)
            if (v[:, 0].max() < lo_b[0]) or (v[:, 0].min() > hi_b[0]) or (v[:, 1].max() < lo_b[1]) or (v[:, 1].min() > hi_b[1]):
                continue
            d, _ = tree.query(_dense(v), k=1, distance_upper_bound=SPACE_UM)
            if np.min(d) < SPACE_UM - tol and (l, frozenset((_name[key], _name[k]))) not in ORIG_BAD:
                return False
    return True

def try_route(key, mask=None):
    """신호 key 의 L4 를 sigma 구간 안에서 연결 (via3 -> PKG). 성공 시 경로 저장."""
    s = signals[key]
    lo, hi = window(key)
    if hi < lo:
        return False
    st = gidx(s.layer_routes[2][-1]) if len(s.layer_routes[2]) else gidx(s.via_coords[3])
    en = gidx(s.via_coords[4])
    m = mask_for(key) if mask is None else mask
    r = astar(m, st, en, hi / UNIT, max(0.0, lo / UNIT))
    if r is None:
        return False
    path, _ = r
    c = to_coords(path)
    c[0] = s.layer_routes[2][-1] if len(s.layer_routes[2]) else c[0]
    s.layer_routes[3] = c
    if not drc_new(key, [3]):
        s.layer_routes[3] = []
        return False
    return True

def conflicts(key, path_cells):
    """path_cells 를 지나는 데 방해가 되는(L4 경로가 간격 안에 있는) 다른 신호들."""
    r = math.ceil(fs.L_L)
    cells = set(path_cells)
    out = []
    for k, o in signals.items():
        if k == key or not routed4(o) or len(o.layer_routes[3]) < 2:
            continue
        for p in o.layer_routes[3]:
            ix, iy = gidx(p)
            if any((ix + a, iy + b) in cells for a in range(-r, r + 1) for b in range(-r, r + 1) if a * a + b * b < fs.L_L ** 2 + 1e-9):
                out.append(k)
                break
    return out

def free_path(key, protected=()):
    """보호 신호를 뺀 다른 신호 L4 경로를 무시한(via3/PKG 는 장애물) sigma 구간 안 경로."""
    s = signals[key]
    lo, hi = window(key)
    tmp = {k: copy.copy(v) for k, v in signals.items()}
    for k, v in tmp.items():
        if k != key and k not in protected:
            v.layer_routes = list(v.layer_routes)
            v.layer_routes[3] = []
    m = mask_for(key, tmp)
    st = gidx(s.layer_routes[2][-1]); en = gidx(s.via_coords[4])
    r = astar(m, st, en, hi / UNIT, max(0.0, lo / UNIT))
    return None if r is None else r[0]

def rip_up(key, max_rounds=MAX_ROUNDS, n_order=4):
    """보호 목록 방식 rip-up: 다시 연결에 실패한 희생 신호는 보호(장애물로 고정)하고 새 경로를 찾는 것을 반복."""
    protected = set()
    victims = []
    for rnd in range(max_rounds):
        p = free_path(key, protected)
        if p is None:
            return False, victims
        victims = conflicts(key, p)
        if not victims:   # 보호 신호만 남긴 상태에서 이미 길이 있음 -> 바로 연결
            if try_route(key):
                return True, victims
            return False, victims
        saved = {k: signals[k].layer_routes[3] for k in victims + [key]}
        bad = set()
        for attempt in range(n_order):
            for k in victims:
                signals[k].layer_routes[3] = []
            if try_route(key):
                order = sorted(victims, key=lambda k: -tw(signals[k], 0)) if attempt == 0 else random.sample(victims, len(victims))
                failed = [k for k in order if not try_route(k)]
                if not failed:
                    return True, victims
                bad.update(failed)
            for k, v in saved.items():
                signals[k].layer_routes[3] = v
        if not bad:
            bad = set(victims)
        protected |= bad
    return False, victims

def dijkstra_map(mask, s, box):
    """box=(x0,x1,y0,y1) 안에서 s 로부터의 최단 길이(격자) 지도. 장애물 mask<0, s 는 열어 둠."""
    x0, x1, y0, y1 = box
    blk = (mask[x0:x1, y0:y1] < 0).copy()
    sx, sy = s[0] - x0, s[1] - y0
    blk[sx, sy] = False
    W, H = blk.shape
    D = np.full((W, H), np.inf)
    D[sx, sy] = 0.0
    q = [(0.0, sx, sy)]
    while q:
        d, x, y = heapq.heappop(q)
        if d > D[x, y]:
            continue
        for dx, dy, c in DIRS:
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H and not blk[nx, ny] and d + c < D[nx, ny]:
                D[nx, ny] = d + c
                heapq.heappush(q, (d + c, nx, ny))
    return D

V_V_UM = fs.V_V * UNIT
_GX = x_min + np.arange(N, dtype=np.float64)[:, None] * UNIT
_GY = y_min + np.arange(M, dtype=np.float64)[None, :] * UNIT

def own_via_block(m, key, js):
    """m 에서 신호 key 의 via js 들과 중심 거리 < V_V 인 격자를 -1 로 (제자리 수정 후 반환)."""
    for j in js:
        vx, vy = signals[key].via_coords[j]
        m[(_GX - vx) ** 2 + (_GY - vy) ** 2 < (V_V_UM - 1e-6) ** 2] = -1
    return m

def via_mask(key):
    if case1:
        m = fs.masking_node_for_via(signals, key, N, M, x_min, y_min, pkg_cand, out[2], 3, 4)
    else:
        m = fs.masking_node_for_via(signals, key, N, M, x_min, y_min, 3, 4)
    return own_via_block(m, key, [2])

def via3_move(key, n_cand=40):
    """via3 위치를 옮겨 L3(via2 -> 새 via3) + L4(새 via3 -> PKG) 를 함께 다시 연결. 길이 합은 sigma 구간 안."""
    s = signals[key]
    old3, old4, oldv = s.layer_routes[2], s.layer_routes[3], list(s.via_coords[3])
    L3old = route_len(old3)
    lo, hi = window(key)
    lo_t, hi_t = (lo + L3old) / UNIT, (hi + L3old) / UNIT
    a = gidx(s.layer_routes[1][-1]) if len(s.layer_routes[1]) else gidx(s.via_coords[2])
    b = gidx(s.via_coords[4])
    if oct_h(*a, *b) > hi_t:
        return False
    mg = int(max(0.0, hi_t - oct_h(*a, *b)) / 2) + 4
    box = (max(0, min(a[0], b[0]) - mg), min(N, max(a[0], b[0]) + mg + 1), max(0, min(a[1], b[1]) - mg), min(M, max(a[1], b[1]) + mg + 1))
    s.layer_routes[2], s.layer_routes[3] = [], []
    m3 = fs.layer3_masking_single(signals, key, N, M, x_min, y_min)
    m4 = mask_for(key)
    mv = via_mask(key)
    D3 = dijkstra_map(m3, a, box)
    D4 = dijkstra_map(m4, b, box)
    T = D3 + D4
    vm = mv[box[0]:box[1], box[2]:box[3]] >= 0
    ok = vm & np.isfinite(T) & (T <= hi_t) & (T >= lo_t - 1e-9) & (m3[box[0]:box[1], box[2]:box[3]] >= 0) & (m4[box[0]:box[1], box[2]:box[3]] >= 0)
    cand = np.argwhere(ok)
    if len(cand) == 0:
        s.layer_routes[2], s.layer_routes[3] = old3, old4
        return False
    order = np.argsort(T[ok])[:n_cand]
    for ci in order:
        vx, vy = cand[ci][0] + box[0], cand[ci][1] + box[2]
        r3 = astar(m3, a, (vx, vy), hi_t - D4[vx - box[0], vy - box[2]] + 1e-6)
        if r3 is None:
            continue
        p3, l3 = r3
        r4 = astar(m4, (vx, vy), b, hi_t - l3, max(0.0, lo_t - l3))
        if r4 is None:
            continue
        p4, _ = r4
        c3, c4 = to_coords(p3), to_coords(p4)
        if len(s.layer_routes[1]):
            c3[0] = s.layer_routes[1][-1]
        s.layer_routes[2], s.layer_routes[3] = c3, c4
        if not drc_new(key, [2, 3]):
            s.layer_routes[2], s.layer_routes[3] = [], []
            continue
        s.via_coords[3] = [float(c3[-1][0]), float(c3[-1][1])]
        result_data.at[s.idx, 'via3_x'], result_data.at[s.idx, 'via3_y'] = s.via_coords[3]
        return True
    s.layer_routes[2], s.layer_routes[3] = old3, old4
    s.via_coords[3] = oldv
    return False

def window_layer(key, l):
    """신호 key 의 layer l(0~3) 길이 허용 구간 (나머지 층 길이는 현재값)."""
    s = signals[key]
    rest = sum(route_len(s.layer_routes[j]) for j in range(4) if j != l)
    if case1 and not C1_SIGMA:
        return s.cri_dist2 * UNIT - rest, s.cri_dist1 * UNIT - rest
    tws = [FROZEN[k] for k, o in signals.items() if k != key and o.group == s.group and k in FROZEN] if FROZEN is not None else [tw(o) for k, o in signals.items() if k != key and o.group == s.group and complete(o)]
    sg = SIGMA[s.group]
    return max(tws) / sg + PAD - rest, min(tws) * sg + PAD - rest

def route_layer(key, l):
    """신호 key 의 L3(l=2) 또는 L4(l=3) 를 현재 via 위치 그대로 다시 연결."""
    s = signals[key]
    lo, hi = window_layer(key, l)
    if hi < lo:
        return False
    st = gidx(s.layer_routes[l - 1][-1]) if len(s.layer_routes[l - 1]) else gidx(s.via_coords[l])
    if l == 3:
        en_c = s.via_coords[4]
        m = mask_for(key)
    else:
        en_c = s.layer_routes[3][0] if len(s.layer_routes[3]) else s.via_coords[3]
        m = fs.layer3_masking_single(signals, key, N, M, x_min, y_min)
    r = astar(m, st, gidx(en_c), hi / UNIT, max(0.0, lo / UNIT))
    if r is None:
        return False
    c = to_coords(r[0])
    if len(s.layer_routes[l - 1]):
        c[0] = s.layer_routes[l - 1][-1]
    if l == 2 and len(s.layer_routes[3]):
        c[-1] = s.layer_routes[3][0]
    s.layer_routes[l] = c
    if not drc_new(key, [l]):
        s.layer_routes[l] = []
        return False
    return True

def conflicts_layer(key, cells, l, rad):
    """layer l 에서 cells 와 rad(격자) 안에 경로가 있는 다른 신호."""
    r = math.ceil(rad)
    offs = [(a, b) for a in range(-r, r + 1) for b in range(-r, r + 1) if a * a + b * b < rad * rad + 1e-9]
    near = set()
    for (x, y) in cells:
        for a, b in offs:
            near.add((x + a, y + b))
    out = []
    for k, o in signals.items():
        if k == key or len(o.layer_routes[l]) < 2:
            continue
        if any(gidx(p) in near for p in o.layer_routes[l]):
            out.append(k)
    return out

def free_l34(key, protected):
    """보호 신호 외 다른 신호의 L3/L4 경로를 지운 상태에서 via3 이동 포함 최단 경로 (p3, p4) 계산."""
    global FROZEN
    s = signals[key]
    FROZEN = {k: tw(o) for k, o in signals.items() if complete(o)}
    saved = {}
    for k, o in signals.items():
        if k != key and k not in protected:
            saved[k] = (o.layer_routes[2], o.layer_routes[3])
            o.layer_routes[2], o.layer_routes[3] = [], []
    old3, old4, oldv = s.layer_routes[2], s.layer_routes[3], list(s.via_coords[3])
    try:
        if via3_move(key):
            return [gidx(p) for p in s.layer_routes[2]], [gidx(p) for p in s.layer_routes[3]], list(s.via_coords[3])
        return None
    finally:
        FROZEN = None
        s.layer_routes[2], s.layer_routes[3], s.via_coords[3] = old3, old4, oldv
        for k, (a, b) in saved.items():
            signals[k].layer_routes[2], signals[k].layer_routes[3] = a, b

def rip_up34(key, max_rounds=MAX_ROUNDS, n_order=3):
    """via3 이동 + L3/L4 rip-up. 재연결 실패한 희생 신호는 보호."""
    s = signals[key]
    protected = set()
    for rnd in range(max_rounds):
        fr = free_l34(key, protected)
        if fr is None:
            return False, len(protected)
        p3, p4, v = fr
        vi = gidx(v)
        vic3 = set(conflicts_layer(key, p3, 2, fs.L_L)) | set(conflicts_layer(key, [vi], 2, fs.V_L))
        vic4 = set(conflicts_layer(key, p4, 3, fs.L_L)) | set(conflicts_layer(key, [vi], 3, fs.V_L))
        vics = sorted(vic3 | vic4)
        saved = {k: (signals[k].layer_routes[2], signals[k].layer_routes[3], list(signals[k].via_coords[3])) for k in vics}
        saved_key = (s.layer_routes[2], s.layer_routes[3], list(s.via_coords[3]))
        bad = set()
        for attempt in range(n_order):
            for k in vic3:
                signals[k].layer_routes[2] = []
            for k in vic4:
                signals[k].layer_routes[3] = []
            if via3_move(key):
                order = vics if attempt == 0 else random.sample(vics, len(vics))
                failed = []
                for k in order:
                    ok = True
                    if k in vic3 and k in vic4:
                        ok = via3_move(k)
                    elif k in vic3 and len(signals[k].layer_routes[2]) == 0:
                        ok = route_layer(k, 2)
                    elif ok and k in vic4 and len(signals[k].layer_routes[3]) == 0:
                        ok = route_layer(k, 3)
                    if not ok:   # 한 층만 걷어낸 희생 신호도 via3 이동(L3+L4 함께)으로 한 번 더 시도
                        ok = via3_move(k)
                    if not ok:
                        failed.append(k)
                if not failed:
                    return True, len(vics)
                bad.update(failed)
            s.layer_routes[2], s.layer_routes[3], s.via_coords[3] = saved_key[0], saved_key[1], list(saved_key[2])
            result_data.at[s.idx, 'via3_x'], result_data.at[s.idx, 'via3_y'] = saved_key[2]
            for k, (a, b, v0) in saved.items():
                signals[k].layer_routes[2], signals[k].layer_routes[3] = a, b
                signals[k].via_coords[3] = list(v0)
                result_data.at[signals[k].idx, 'via3_x'], result_data.at[signals[k].idx, 'via3_y'] = v0
        if not bad:
            bad = set(vics)
        protected |= bad
    return False, len(protected)

def layer_mask(key, l):
    if l == 3:
        return mask_for(key)
    if l == 2:
        return fs.layer3_masking_single(signals, key, N, M, x_min, y_min)
    return fs.layer2_masking_single(signals, key, N, M, x_min, y_min)

def lengthen(key, extra_um, layers=(3, 1, 2), n_cand=30):
    """신호 key 의 한 층(L4, L2, L3 순) 경로를 우회시켜 TW 를 extra_um 이상 늘림 (sigma 구간 안). 경유점 방식."""
    s = signals[key]
    for l in layers:
        cur = s.layer_routes[l]
        if len(cur) < 2:
            continue
        lo_l, hi_l = window_layer(key, l)
        want_lo = route_len(cur) + extra_um
        if want_lo > hi_l:
            continue
        a, b = gidx(cur[0]), gidx(cur[-1])
        s.layer_routes[l] = []
        m = layer_mask(key, l)
        lo_c, hi_c = want_lo / UNIT, hi_l / UNIT
        mg = int(hi_c / 2) + 4
        box = (max(0, min(a[0], b[0]) - mg), min(N, max(a[0], b[0]) + mg + 1), max(0, min(a[1], b[1]) - mg), min(M, max(a[1], b[1]) + mg + 1))
        Da, Db = dijkstra_map(m, a, box), dijkstra_map(m, b, box)
        T = Da + Db
        sl = (slice(box[0], box[1]), slice(box[2], box[3]))
        ok = np.isfinite(T) & (T >= lo_c) & (T <= hi_c) & (m[sl] >= 0)
        cand = np.argwhere(ok)
        order = np.argsort(T[ok])[:n_cand] if len(cand) else []
        for ci in order:
            w = (cand[ci][0] + box[0], cand[ci][1] + box[2])
            r1 = astar(m, a, w, Da[w[0] - box[0], w[1] - box[2]] + 1e-6)
            if r1 is None:
                continue
            p1, l1 = r1
            m2 = m.copy()   # 자기 자신과의 간격: 첫 구간을 장애물로 (경유점 근처 2칸 제외)
            rr = math.ceil(fs.L_L)
            for (x, y) in p1[:-3]:
                m2[max(0, x - rr):x + rr + 1, max(0, y - rr):y + rr + 1] = -1
            m2[a] = 0
            r2 = astar(m2, w, b, hi_c - l1, max(0.0, lo_c - l1))
            if r2 is None:
                continue
            path = p1 + r2[0][1:]
            c = to_coords(path)
            c[0], c[-1] = cur[0], cur[-1]
            s.layer_routes[l] = c
            if not drc_new(key, [l]):
                s.layer_routes[l] = []
                continue
            return True
        s.layer_routes[l] = cur
    return False

def free_tw(key, protected=()):
    """via3 이동 + 다른 신호 L3/L4 무시 상태에서 key 가 가질 수 있는 최소 TW (um). 불가능하면 None."""
    global FROZEN
    s = signals[key]
    old = (s.layer_routes[2], s.layer_routes[3], list(s.via_coords[3]))
    FROZEN = {k: tw(o) for k, o in signals.items() if complete(o)}
    saved = {}
    for k, o in signals.items():
        if k != key and k not in protected:
            saved[k] = (o.layer_routes[2], o.layer_routes[3])
            o.layer_routes[2], o.layer_routes[3] = [], []
    s.layer_routes[2], s.layer_routes[3] = [], []
    try:
        a = gidx(s.layer_routes[1][-1]); b = gidx(s.via_coords[4])
        mg = 80
        box = (max(0, min(a[0], b[0]) - mg), min(N, max(a[0], b[0]) + mg + 1), max(0, min(a[1], b[1]) - mg), min(M, max(a[1], b[1]) + mg + 1))
        m3 = fs.layer3_masking_single(signals, key, N, M, x_min, y_min); m4 = mask_for(key); mv = via_mask(key)
        T = dijkstra_map(m3, a, box) + dijkstra_map(m4, b, box)
        sl = (slice(box[0], box[1]), slice(box[2], box[3]))
        t = float(np.min(np.where((mv[sl] >= 0) & (m3[sl] >= 0) & (m4[sl] >= 0), T, np.inf)))
        if not np.isfinite(t):
            return None
        return route_len(s.layer_routes[0]) + route_len(s.layer_routes[1]) + t * UNIT - PAD
    finally:
        FROZEN = None
        s.layer_routes[2], s.layer_routes[3], s.via_coords[3] = old
        for k, (x, y) in saved.items():
            signals[k].layer_routes[2], signals[k].layer_routes[3] = x, y

def raise_group_min(key, margin_um=2.0, steps=4, step_um=10.0):
    """sigma 때문에 막힌 key 를 위해 같은 그룹의 짧은 신호들을 늘려 최소 TW 를 올리고 다시 연결 시도."""
    s = signals[key]
    if case1 and not C1_SIGMA:
        return False, 0
    best = free_tw(key)
    if best is None:
        return False, 0
    sg = SIGMA[s.group]
    snap = {k: ([o.layer_routes[l] for l in range(4)], list(o.via_coords[3])) for k, o in signals.items()}
    n_len = 0
    for st in range(steps):
        target = (best + margin_um + st * step_um) / sg
        grp = sorted((tw(o), k) for k, o in signals.items() if k != key and o.group == s.group and complete(o))
        stuck = False
        for t, k in grp:
            if t >= target:
                break
            if not lengthen(k, target - t + 0.5):
                stuck = True
                break
            n_len += 1
        if stuck:
            break
        if try_route(key) or via3_move(key):
            return True, n_len
        ok, _ = rip_up34(key)
        if ok:
            return True, n_len
    for k, (rs, v) in snap.items():   # 실패하면 늘린 것 모두 되돌림
        o = signals[k]
        o.layer_routes = list(rs)
        o.via_coords[3] = v
        result_data.at[o.idx, 'via3_x'], result_data.at[o.idx, 'via3_y'] = v
    return False, 0

t0 = time.time()
failed =[k for k, s in signals.items() if not routed4(s) and all(len(s.layer_routes[l]) >= 1 for l in range(3))]
log = []
for k in sorted(failed, key=lambda k: -tw(signals[k], 0)):
    s = signals[k]
    lo, hi = window(k)
    if try_route(k):
        how, vic = 'direct', []
    else:
        ok, vic = rip_up(k)
        how = 'ripup' if ok else 'fail'
        if not ok and USE_VIA3 and via3_move(k):
            how = 'via3'
        elif not ok and USE_VIA3:
            ok2, nv = rip_up34(k)
            if ok2:
                how, vic = 'via3_ripup', list(range(nv))
            elif USE_LEN:
                ok3, nl = raise_group_min(k)
                if ok3:
                    how, vic = f'lengthen{nl}', []
    log.append(dict(net=s.netname, group=s.group, lo=round(lo, 1), hi=round(hi, 1), how=how, n_victims=len(vic),
                    L4=round(route_len(s.layer_routes[3]), 1) if routed4(s) else None))
    print(log[-1], flush=True)

# ---- [7s] 그룹 Dev 보정 (논문 IV-B-6 마지막 문장) ----
dev_log = []
if os.environ.get('FIX_DEV', '1') == '1':
    for g in sorted(SIGMA):
        sg = SIGMA[g]
        keys = [k for k, o in signals.items() if o.group == g and complete(o)]
        if len(keys) < 2:
            continue
        tws0 = [tw(signals[k]) for k in keys]
        d0 = max(tws0) / min(tws0) - 1
        n_len, why, rnd = 0, 'ok', 0
        while True:                       # 한 바퀴: 목표보다 짧은 신호를 짧은 순서로 한 번씩 늘려 봄 (실패한 신호는 건너뜀)
            tws = {k: tw(signals[k]) for k in keys}
            mx = max(tws.values())
            if mx <= min(tws.values()) * sg + 1e-6:
                break
            target = (mx + 2.0) / sg
            ok_round = 0
            for k in sorted(keys, key=lambda j: tws[j]):
                t = tw(signals[k])
                if t >= target:
                    break
                others = min(tw(signals[j]) for j in keys if j != k)
                cap = others * sg - min(10.0, 0.3 * (sg - 1) * others)
                want = min(target, cap) - t + 0.5
                if want > 0.5 and lengthen(k, want):   # fix4 lengthen() 기본 인자 그대로 (층 L4, L2, L3 순, 후보 30)
                    ok_round += 1
            n_len += ok_round; rnd += 1
            if ok_round == 0:
                why = 'no signal could be lengthened'
                break
        tws1 = [tw(signals[k]) for k in keys]
        dev_log.append(dict(group=g, dev_before=round(d0 * 100, 2), dev_after=round((max(tws1) / min(tws1) - 1) * 100, 2), n_lengthened=n_len, stop=why))
        print(dev_log[-1], flush=True)
log.append(dict(dev_correction=dev_log))
sec = time.time() - t0

# 저장 (원 실행 폴더는 건드리지 않음): routing 코드 사본 + step15 pkl + 지표
ort = os.path.join(out_dir, 'routing')
os.makedirs(os.path.join(ort, 'pkl'), exist_ok=True)
for f in glob.glob(os.path.join(rt, '*.py')):
    shutil.copy(f, ort)
shutil.copy(os.path.join(ROOT, 'common', 'xp_metrics.py'), ort)
with open(os.path.join(ort, 'pkl', f'signals_{version}_step15.pkl'), 'wb') as f:
    pickle.dump(signals, f)
with open(os.path.join(ort, 'pkl', f'result_{version}_step15.pkl'), 'wb') as f:
    pickle.dump(result_data, f)
with open(os.path.join(out_dir, 'fix_log.json'), 'w', encoding='utf-8') as f:
    json.dump({'run': run_dir, 'version': version, 'seconds': round(sec, 1), 'signals': log}, f, ensure_ascii=False, indent=1)
r = subprocess.run([sys.executable, 'xp_metrics.py', version, out_dir, '15'], cwd=ort, capture_output=True, text=True,
                   encoding='utf-8', errors='replace', env=dict(os.environ, PYTHONIOENCODING='utf-8'))
print(r.stdout[-1500:], r.stderr[-1500:])
print(f'TIME {sec:.1f}s')
