import os
from setting import *
from entities import *

def preprocessing(parameter_file_dir):
    parameter_file = pd.read_csv(parameter_file_dir, encoding="cp949")
    param_dict = dict(zip(parameter_file['name'], parameter_file['value']))


    version = param_dict['version']


    origin_file_dir = param_dict['origin_file_dir']                         # 배치 결과 파일
    pkg_candidate_file_dir = param_dict['pkg_candidate_file_dir']           # PKG BUMP 후보군
    result_file_dir = param_dict['result_file_dir']                         # Placement 결과 파일
    # [2026-11-22 bench] case1_heuristic 합성 인스턴스: 배치 단계가 실행 폴더에 남긴 bench_testcase.txt 의 base/pkg 경로를 사용
    #   (라우팅: cwd = <run>/routing, 후처리 fix_l4v_c1: cwd = 복사된 routing 폴더 -> 둘 다 상위 폴더에서 찾음)
    # [2026-11-22 bench2] --placement-from 으로 배치를 가져오면 bench_testcase.txt 가 복사되지 않음 -> HBM_TESTCASE(실행기가 설정)로도 찾고,
    #   찾으면 실행 폴더에 bench_testcase.txt 를 남겨 후처리(fix_l4v_c1)도 같은 입력을 쓰게 함.
    #   bench2 는 합성 인스턴스 전용: 입력을 못 찾으면 실제 Case 1 파일(parameters.csv 의 경로)로 넘어가지 않고 멈춤.
    _found = False
    for _cand in (os.path.join(os.environ.get('HBM_OUT_DIR', ''), 'bench_testcase.txt'), os.path.join('..', 'bench_testcase.txt')):
        if _cand and os.path.exists(_cand):
            with open(_cand, encoding='utf-8') as _f:
                _lines = [l.strip() for l in _f if l.strip()]
            origin_file_dir, pkg_candidate_file_dir = _lines[0], _lines[1]
            _found = True
            break
    if not _found and os.environ.get('HBM_TESTCASE'):
        origin_file_dir = os.environ['HBM_TESTCASE']
        pkg_candidate_file_dir = os.path.join(os.path.dirname(origin_file_dir), os.path.basename(origin_file_dir).replace('base_die_bump', 'pkg_bump'))
        _found = True
        if os.environ.get('HBM_OUT_DIR') and os.path.isdir(os.environ['HBM_OUT_DIR']):
            with open(os.path.join(os.environ['HBM_OUT_DIR'], 'bench_testcase.txt'), 'w', encoding='utf-8') as _f:
                _f.write(origin_file_dir + '\n' + pkg_candidate_file_dir + '\n')
    if not _found:
        raise RuntimeError('[bench2] 합성 인스턴스 입력(bench_testcase.txt / HBM_TESTCASE)을 찾지 못함 - 실제 Case 1 파일로 대체하지 않고 중단')
    print('[bench] origin:', origin_file_dir, '| pkg:', pkg_candidate_file_dir)

    origin_data = pd.read_csv(origin_file_dir)
    origin_data['tsv_y'] = [int(value) for value in round(origin_data['tsv_y'], -1)]


    pkg_candidate_data = pd.read_csv(pkg_candidate_file_dir)
    x_min, x_max = pkg_candidate_data['bump_x'].min(), pkg_candidate_data['bump_x'].max()
    y_min, y_max = pkg_candidate_data['bump_y'].min(), pkg_candidate_data['bump_y'].max()
    # [2026-11-22 bench2] 라우팅 격자를 PKG 영역이 아니라 base bump(origin) 와 PKG 를 모두 덮는 범위로.
    #   case1_heuristic 합성 인스턴스는 base 영역(x -6250~6230, y -6250~6230)이 PKG 영역(x -6250~6100, y -6100~6250)을
    #   벗어나 격자 밖 base bump 마스킹에서 IndexError (c1bench_i1_st). 실제 Case 1 은 base 가 PKG 안쪽이라 결과 동일.
    #   격자 원점은 UNIT 배수만큼만 움직이므로 배치 좌표와 정렬 유지 (배치 격자는 그대로 PKG 기준)
    x_min, x_max = min(x_min, origin_data['tsv_x'].min()), max(x_max, origin_data['tsv_x'].max())
    y_min, y_max = min(y_min, origin_data['tsv_y'].min()), max(y_max, origin_data['tsv_y'].max())
    assert (x_min - pkg_candidate_data['bump_x'].min()) % UNIT == 0 and (y_min - pkg_candidate_data['bump_y'].min()) % UNIT == 0, 'grid origin not aligned to UNIT'
    gnd_set_origin(pkg_candidate_data, x_min, y_min)   # [gnd]
    x_gridline = np.arange(x_min, x_max + 1, UNIT)
    y_gridline = np.arange(y_min, y_max + 1, UNIT)


    result_data = pd.read_csv(result_file_dir)
    ## 1ㄷ2 관계는 우선 하나만 먼저
    for net_name in result_data['netname'].unique():
        subset_indices = result_data[result_data['netname'] == net_name].index.tolist()
        if len(subset_indices) != 1:
            result_data = result_data.drop(subset_indices[1:])

    group_lengths = defaultdict(list)
    for _, row in result_data.iterrows():
        dx = abs(row["via1_x"] - row["tsv_x"])
        dy = abs(row["via1_y"] - row["tsv_y"])
        dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy) # L1

        dx = abs(row["via2_x"] - row["via1_x"])
        dy = abs(row["via2_y"] - row["via1_y"])
        dist += max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy) # L2

        dx = abs(row["via3_x"] - row["via2_x"])
        dy = abs(row["via3_y"] - row["via2_y"])
        dist += max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy) # L3

        dx = abs(row["bump_x_post"] - row["via3_x"])
        dy = abs(row["bump_y_post"] - row["via3_y"])
        dist += max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy) # L4

        group_lengths[row["group"]].append(dist)

    max_group_lengths = {}
    min_group_lengths = {}
    for group, lengths in group_lengths.items():
        max_group_lengths[group] = max(lengths)
        min_group_lengths[group] = min(lengths)
    
    signals = {idx: signal(idx, i, row, max_group_lengths, min_group_lengths) for i, (idx, row) in enumerate(result_data.iterrows())}

    return param_dict, version, origin_data, pkg_candidate_data, result_data, x_gridline, y_gridline, x_min, y_min, signals

_PKL_CACHE = {}  # [revision] 중간 단계 pkl 은 메모리에서 주고받음 (HBM_SAVE_ALL_PKL=1 이면 전부 디스크 저장)
_PKL_KEEP = {"13", "14"}

def save_pkl(version, step, signals, result_data):
    _PKL_CACHE[(str(version), str(step))] = (signals, result_data)
    if str(step) in _PKL_KEEP or os.environ.get("HBM_SAVE_ALL_PKL", "0") == "1":
        os.makedirs('./pkl', exist_ok=True)
        with open(f'./pkl/signals_{version}_step{step}.pkl', 'wb') as f:
            pickle.dump(signals, f)
        with open(f'./pkl/result_{version}_step{step}.pkl', 'wb') as f:
            pickle.dump(result_data, f)

def read_pkl(version, step):
    key = (str(version), str(step))
    if key in _PKL_CACHE:
        return _PKL_CACHE[key]
    with open(f'./pkl/signals_{version}_step{step}.pkl', 'rb') as f:
        signals = pickle.load(f)
    with open(f'./pkl/result_{version}_step{step}.pkl', 'rb') as f:
        result_data = pickle.load(f)
    return signals, result_data



def make_subgroup(result_data, layer):
    if layer == 1:
        sx, sy, ex, ey = 'tsv_x', 'tsv_y', 'via1_x', 'via1_y'
    elif layer == 2:
        sx, sy, ex, ey = 'via1_x', 'via1_y', 'via2_x', 'via2_y'
    elif layer == 3:
        sx, sy, ex, ey = 'via2_x', 'via2_y', 'via3_x', 'via3_y'
    elif layer == 4:
        sx, sy, ex, ey = 'via3_x', 'via3_y', 'bump_x_post', 'bump_y_post'

    # DBSCAN을 사용하여 소그룹 생성
    eps = 100           # Cluster를 구성하는 최소 거리 (100)
    min_samples = 2     # Cluster를 구성할 때 필요한 최소 데이터 포인터의 수

    coord_data = result_data[['tsv_x', 'tsv_y']].to_numpy()
    dbscan_model = DBSCAN(eps=eps, min_samples=min_samples)
    dbscan_model.fit(coord_data)
    result_data['subgroup'] = dbscan_model.labels_
    result_data['subgroup'] = result_data['subgroup'].astype(int)

    # subgroup별 꼬임 계산
    subgroup_scores = {}
    for sg, group_df in result_data.groupby('subgroup'):
        segs = [((row[sx], row[sy]), (row[ex], row[ey])) for _, row in group_df.iterrows()]

        cross_count = 0
        for i in range(len(segs)):
            for j in range(i+1, len(segs)):
                if is_intersect(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                    cross_count += 1

        subgroup_scores[sg] = cross_count

    # 꼬임 정도 많은 순서대로 정렬
    sorted_groups = sorted(subgroup_scores.items(), key=lambda x: x[1], reverse=True)
    mapping = {old: new for new, (old, _) in enumerate(sorted_groups)}
    result_data['subgroup'] = result_data['subgroup'].map(mapping)

    # plotting
    fig, ax = plt.subplots(figsize=(16, 16))
    cmap = plt.cm.get_cmap("nipy_spectral", result_data['subgroup'].nunique())
    for sg, group_df in result_data.groupby('subgroup'):
        color = cmap(sg)
        ax.scatter(group_df['tsv_x'], group_df['tsv_y'], color=color, s=20, label=f"Subgroup {sg}")
    ax.set_title("Subgroups sorted by crossing count")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Subgroups", loc="center left", bbox_to_anchor=(1, 0.5))
    fig.subplots_adjust(right=0.8)
    plt.savefig(f"subgroups_plot_layer{layer}.png", dpi=300, bbox_inches="tight")

    return result_data

@njit
def ccw_b(A, B, C):
    return (C[1]-A[1])*(B[0]-A[0]) > (B[1]-A[1])*(C[0]-A[0])

@njit
def is_intersect(A, B, C, D):
    # 두 선분 AB, CD가 교차하는지 확인
    return ccw_b(A,C,D) != ccw_b(B,C,D) and ccw_b(A,B,C) != ccw_b(A,B,D)

def calculate_dist(signals, layer, print=False):
    for i, sig in enumerate(signals.values()):
        route = sig.layer_routes[layer-1]
        if len(route) < 1:
            sx, sy = sig.via_coords[layer-1]
            ex, ey = sig.via_coords[layer]
            sig.dist[layer-1] = heuristic(sx, sy, ex, ey)/UNIT
            continue
        total_dist = 0
        px, py = route[0]
        for x, y in route[1:]:
            if px != x and py != y: # 대각 이동
                total_dist += SQRT2
            else: # 직진
                total_dist += 1
            px, py = x, y
        sig.dist[layer-1] = total_dist

    if print:
        print_dist(signals)



@njit(fastmath=True, boundscheck=False)
def ccw_i(p1, p2, p3):
    """세 점의 방향성을 계산합니다."""
    val = (p2[0] - p1[0]) * (p3[1] - p1[1]) - (p2[1] - p1[1]) * (p3[0] - p1[0])
    
    if val == 0:
        return 0
    return 1 if val > 0 else -1

@njit(fastmath=True, boundscheck=False)
def on_segment(p1, p2, p):
    """점 p가 p1p2 선분 위에 있는지 확인합니다."""
    # NumPy 배열에서는 np.min/np.max 대신 Python의 min/max를 사용해야 합니다.
    return (min(p1[0], p2[0]) <= p[0] <= max(p1[0], p2[0])) and \
           (min(p1[1], p2[1]) <= p[1] <= max(p1[1], p2[1]))

@njit(fastmath=True)
def segments_intersect(p1, p2, p3, p4):
    """선분 p1p2와 선분 p3p4가 교차하는지 확인합니다."""
    
    o1 = ccw_i(p1, p2, p3)
    o2 = ccw_i(p1, p2, p4)
    o3 = ccw_i(p3, p4, p1)
    o4 = ccw_i(p3, p4, p2)

    if o1 != o2 and o3 != o4:
        return True
        
    if o1 == 0 and on_segment(p1, p2, p3): return True
    if o2 == 0 and on_segment(p1, p2, p4): return True
    if o3 == 0 and on_segment(p3, p4, p1): return True
    if o4 == 0 and on_segment(p3, p4, p2): return True

    return False

@njit(fastmath=True, boundscheck=False)
def bounding_box_far(a1, a2, b1, b2, threshold=50.0):
    min_ax, max_ax = min(a1[0], a2[0]), max(a1[0], a2[0])
    min_ay, max_ay = min(a1[1], a2[1]), max(a1[1], a2[1])
    min_bx, max_bx = min(b1[0], b2[0]), max(b1[0], b2[0])
    min_by, max_by = min(b1[1], b2[1]), max(b1[1], b2[1])
    if min_ax - max_bx > threshold or min_bx - max_ax > threshold:
        return True
    if min_ay - max_by > threshold or min_by - max_ay > threshold:
        return True
    return False

@njit(fastmath=True, boundscheck=False)
def check_conflict(route1, route2):
    # route1과 route2가 너무 멀리 떨어져 있어서 충돌할 가능성이 아예 없는지 판단
    if bounding_box_far(route1[0], route1[-1], route2[0], route2[-1]):
        return False
    
    # route1의 모든 선분 (p1, p2)를 순회
    for i in range(len(route1) - 1):
        p1 = route1[i]
        p2 = route1[i+1] # route1의 i번째 점과 i+1번째 점이 하나의 선분

        # route2의 모든 선분 (p3, p4)를 순회
        for j in range(len(route2) - 1):
            p3 = route2[j]
            p4 = route2[j+1] # route2의 j번째 점과 j+1번째 점이 하나의 선분
            
            # 두 선분 (p1-p2)와 (p3-p4)가 교차하는지 검사
            if segments_intersect(p1, p2, p3, p4):
                return True # 충돌하는 선분 쌍을 찾으면 즉시 종료

    return False # 모든 쌍을 검사했지만 충돌 없음



@njit
def cal_xy_txy(rows, cols, x_idx, y_idx, r):
    # masking_node에서 잘라낼 실제 범위
    x1 = max(0, x_idx - r)
    x2 = min(rows, x_idx + r + 1)
    y1 = max(0, y_idx - r)
    y2 = min(cols, y_idx + r + 1)
        
    # circle_template에서 잘라낼 상대 범위 계산
    tx1 = x1 - (x_idx - r)
    tx2 = tx1 + (x2 - x1)
    ty1 = y1 - (y_idx - r)
    ty2 = ty1 + (y2 - y1)

    return int(x1), int(x2), int(y1), int(y2), int(tx1), int(tx2), int(ty1), int(ty2)

# [2026-11-23 gnd] L2-L3 ground via 격자 = 고정 장애물. 환경변수 HBM_GND_PITCH (μm, 없거나 0 이면 끔 = 원래 코드와 같음)
#   격자 = via2 후보 격자 사이 정중앙: PKG 후보 최소 좌표 (+p/2, +p/2) 에서 p 간격 (배치 코드 new_function.gnd_far 와 같은 정의)
#   L2, L3 배선 마스크: ground via 중심에서 V_L (= (VIA+LINE)/2 + SPACE, 17.5 μm) 안쪽 막음 (다른 신호 via 와 같은 규칙)
#   via 위치 마스크 (masking_node_for_via): V_V (= VIA + SPACE, 25 μm) 안쪽 막음. via1/via2/via3 는 모두 L2 또는 L3 에 걸리므로 항상 적용
GND_PITCH = int(float(os.environ.get('HBM_GND_PITCH', '0') or 0))
_GND_ORIGIN = {}      # preprocessing 에서 채움: pkg_x0, pkg_y0 (격자 기준), grid_x0, grid_y0 (라우팅 격자 원점)
_GND_CACHE = {}

def gnd_set_origin(pkg_candidate_data, x_min, y_min):
    _GND_ORIGIN.update(pkg_x0=int(pkg_candidate_data['bump_x'].min()), pkg_y0=int(pkg_candidate_data['bump_y'].min()),
                       pkg_x1=int(pkg_candidate_data['bump_x'].max()), pkg_y1=int(pkg_candidate_data['bump_y'].max()),
                       grid_x0=int(x_min), grid_y0=int(y_min))
    if GND_PITCH > 0:
        print(f'[gnd] ground via 격자 {GND_PITCH} um (L2-L3 장애물), 기준 ({_GND_ORIGIN["pkg_x0"]}, {_GND_ORIGIN["pkg_y0"]})', flush=True)

def gnd_centers():
    o = _GND_ORIGIN; h = GND_PITCH // 2
    gx = np.arange(o['pkg_x0'] + h, o['pkg_x1'], GND_PITCH); gy = np.arange(o['pkg_y0'] + h, o['pkg_y1'], GND_PITCH)
    return gx, gy

def gnd_cells(rows, cols, x_min=None, y_min=None, kind='L'):
    """ground via 때문에 막히는 칸 (rows x cols bool). kind='L' 배선(V_L), 'V' via 중심(V_V)
    x_min, y_min = 그 마스크의 원점 (개선 단계는 신호 몇 개를 둘러싼 작은 창이라 원점이 매번 다름 -> 호출하는 쪽 원점 그대로 사용).
    좌표 -> 칸 변환은 기존 코드와 같은 (좌표 - 원점) // UNIT"""
    x_min = _GND_ORIGIN['grid_x0'] if x_min is None else x_min
    y_min = _GND_ORIGIN['grid_y0'] if y_min is None else y_min
    key = (rows, cols, float(x_min), float(y_min), kind)
    if key in _GND_CACHE:
        return _GND_CACHE[key]
    r, tpl = (math.ceil(V_L), V_L_circle_template) if kind == 'L' else (math.ceil(V_V), V_V_circle_template)
    cells = np.zeros((rows, cols), dtype=bool)
    gx, gy = gnd_centers()
    xi_all = ((gx - x_min) // UNIT).astype(np.int64); yi_all = ((gy - y_min) // UNIT).astype(np.int64)
    xi_all = xi_all[(xi_all >= -r) & (xi_all < rows + r)]; yi_all = yi_all[(yi_all >= -r) & (yi_all < cols + r)]   # 창 안쪽만
    for xi in xi_all:
        for yi in yi_all:
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, int(xi), int(yi), r)
            if x2 > x1 and y2 > y1:
                cells[x1:x2, y1:y2] |= tpl[tx1:tx2, ty1:ty2]
    if len(_GND_CACHE) > 16:   # 작은 창은 매번 달라서 캐시가 커지지 않게
        _GND_CACHE.clear()
    _GND_CACHE[key] = cells
    return cells

def apply_gnd(masking, x_min=None, y_min=None, kind='L'):
    """마스크(2D 또는 신호별 3D)에 ground via 장애물(-1) 추가. 격자가 꺼져 있으면 그대로 반환"""
    if GND_PITCH <= 0:
        return masking
    cells = gnd_cells(masking.shape[-2], masking.shape[-1], x_min, y_min, kind)
    if masking.ndim == 3:
        masking[:, cells] = -1
    else:
        masking[cells] = -1
    return masking

@njit(fastmath=True, boundscheck=False)
def masking_route(masking_nodes, route, x_min, y_min):
    n, rows, cols = masking_nodes.shape

    r = math.ceil(L_L)
    circle_template = L_L_circle_template
    for x, y in route:
        x_idx = int((x - x_min) // UNIT)
        y_idx = int((y - y_min) // UNIT)

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
        sub_template = circle_template[tx1:tx2, ty1:ty2]
        h, w = x2 - x1, y2 - y1
        for r_idx in range(h):
            for c_idx in range(w):
                if sub_template[r_idx, c_idx]:
                    masking_nodes[:, x1 + r_idx, y1 + c_idx] = -1

    return masking_nodes

@njit(fastmath=True, boundscheck=False)
def masking_layer1_for_improve(masking_nodes, idx_arr, base_x_arr, base_y_arr, via1_x_arr, via1_y_arr, dummy_x_arr, dummy_y_arr, target_signals):
    n, rows, cols = masking_nodes.shape

    # dummy Masking
    r_B = math.ceil(B_L)
    circle_template_B = B_L_circle_template
    for i in range(len(dummy_x_arr)):
        x_idx, y_idx = dummy_x_arr[i], dummy_y_arr[i]
        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_B)
        sub_template = circle_template_B[tx1:tx2, ty1:ty2]

        h, w = x2 - x1, y2 - y1
        for s_idx in range(n):
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    for i in range(len(idx_arr)):
        if idx_arr[i] in target_signals:
            t_idx = target_signals.index(idx_arr[i])
            mask_indices = []
            for idx in range(n):
                if idx != t_idx:
                    mask_indices.append(idx)

            # Via1 Masking
            x_idx, y_idx = via1_x_arr[i], via1_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
            sub_template = circle_template_V[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in mask_indices:
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

            # Base Masking 해제
            x_idx, y_idx = base_x_arr[i], base_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_B)
            sub_template = circle_template_B[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[t_idx, x1 + r_idx, y1 + c_idx] = 0
        else:
            # Via1 Masking
            x_idx, y_idx = via1_x_arr[i], via1_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
            sub_template = circle_template_V[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in range(n):
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    return masking_nodes

@njit(fastmath=True, boundscheck=False)
def masking_layer2_for_improve(masking_nodes, idx_arr, via1_x_arr, via1_y_arr, via2_x_arr, via2_y_arr, target_signals):
    n, rows, cols = masking_nodes.shape

    r = math.ceil(V_L)
    circle_template = V_L_circle_template
    for i in range(len(idx_arr)):
        if idx_arr[i] in target_signals:
            t_idx = target_signals.index(idx_arr[i])
            mask_indices = []
            for idx in range(n):
                if idx != t_idx:
                    mask_indices.append(idx)

            # Via1 Masking
            x_idx, y_idx = via1_x_arr[i], via1_y_arr[i]

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
            sub_template = circle_template[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in mask_indices:
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

            # Via2 Masking
            x_idx, y_idx = via2_x_arr[i], via2_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
            sub_template = circle_template[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in mask_indices:
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1
        else:
            # Via1 Masking
            x_idx, y_idx = via1_x_arr[i], via1_y_arr[i]

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
            sub_template = circle_template[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in range(n):
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

            # Via2 Masking
            x_idx, y_idx = via2_x_arr[i], via2_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
            sub_template = circle_template[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in range(n):
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    # [gnd] 이 함수는 개선 단계의 작은 창에 쓰이고 창 원점을 받지 않음 -> ground via 는 호출하는 layer_masking 에서 창 원점으로 추가
    return masking_nodes

@njit(fastmath=True, boundscheck=False)
def masking_layer3_for_improve(masking_nodes, idx_arr, via2_x_arr, via2_y_arr, via3_x_arr, via3_y_arr, target_signals):
    n, rows, cols = masking_nodes.shape

    r = math.ceil(V_L)
    circle_template = V_L_circle_template
    for i in range(len(idx_arr)):
        if idx_arr[i] in target_signals:
            t_idx = target_signals.index(idx_arr[i])
            mask_indices = []
            for idx in range(n):
                if idx != t_idx:
                    mask_indices.append(idx)

            # Via2 Masking
            x_idx, y_idx = via2_x_arr[i], via2_y_arr[i]

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
            sub_template = circle_template[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in mask_indices:
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

            # Via3 Masking
            x_idx, y_idx = via3_x_arr[i], via3_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
            sub_template = circle_template[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in mask_indices:
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1
        else:
            # Via2 Masking
            x_idx, y_idx = via2_x_arr[i], via2_y_arr[i]

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
            sub_template = circle_template[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in range(n):
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

            # Via3 Masking
            x_idx, y_idx = via3_x_arr[i], via3_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
            sub_template = circle_template[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in range(n):
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    # [gnd] 이 함수는 개선 단계의 작은 창에 쓰이고 창 원점을 받지 않음 -> ground via 는 호출하는 layer_masking 에서 창 원점으로 추가
    return masking_nodes

@njit(fastmath=True, boundscheck=False)
def masking_layer4_for_improve(masking_nodes, idx_arr, via3_x_arr, via3_y_arr, via4_x_arr, via4_y_arr, dummy_x_arr, dummy_y_arr, target_signals):
    n, rows, cols = masking_nodes.shape

    # dummy Masking
    r_P = math.ceil(P_L)
    circle_template_P = P_L_circle_template
    for i in range(len(dummy_x_arr)):
        x_idx, y_idx = dummy_x_arr[i], dummy_y_arr[i]
        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_P)
        sub_template = circle_template_P[tx1:tx2, ty1:ty2]

        h, w = x2 - x1, y2 - y1
        for s_idx in range(n):
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    for i in range(len(idx_arr)):
        if idx_arr[i] in target_signals:
            t_idx = target_signals.index(idx_arr[i])
            mask_indices = []
            for idx in range(n):
                if idx != t_idx:
                    mask_indices.append(idx)

            # Via3 Masking
            x_idx, y_idx = via3_x_arr[i], via3_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
            sub_template = circle_template_V[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in mask_indices:
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

            # Via4(PKG) Masking 해제
            x_idx, y_idx = via4_x_arr[i], via4_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_P)
            sub_template = circle_template_P[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[t_idx, x1 + r_idx, y1 + c_idx] = 0
        else:
            # Via3 Masking
            x_idx, y_idx = via3_x_arr[i], via3_y_arr[i]
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
            sub_template = circle_template_V[tx1:tx2, ty1:ty2]

            h, w = x2 - x1, y2 - y1
            for s_idx in range(n):
                for r_idx in range(h):
                    for c_idx in range(w):
                        if sub_template[r_idx, c_idx]:
                            masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    return masking_nodes

def layer1_masking(origin_data, result_data, x_min, y_min, masking_nodes):
    n, rows, cols = masking_nodes.shape
    # Base/Dummy Bump Masking 
    r_B = math.ceil(B_L)
    circle_template_B = B_L_circle_template
    for idx, row in origin_data.iterrows():
        x, y = row['tsv_x'], row['tsv_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT
        
        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_B)
        sub_template = circle_template_B[tx1:tx2, ty1:ty2]

        h, w = x2 - x1, y2 - y1
        for s_idx in range(n):
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    for i, (idx, row) in enumerate(result_data.iterrows()):
        mask_indices = np.where(np.arange(n) != i)[0]  # i번째 제외

        # Via1 Masking
        x, y = row['via1_x'], row['via1_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_V[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

        # Base Bump Masking 해제
        x, y = row['tsv_x'], row['tsv_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_B)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_B[tx1:tx2, ty1:ty2]
        target_area[i][sub_template] = 0

    return masking_nodes

def layer2_masking(result_data, x_min, y_min, masking_nodes): 
    n, rows, cols = masking_nodes.shape

    # Via Masking
    r = math.ceil(V_L)
    circle_template = V_L_circle_template
    for i, (idx, row) in enumerate(result_data.iterrows()):
        mask_indices = np.where(np.arange(n) != i)[0]  # i번째 제외

        # Via1 Masking
        x, y = row['via1_x'], row['via1_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

        # Via2 Masking
        x, y = row['via2_x'], row['via2_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1
    
    masking_nodes = apply_gnd(masking_nodes, x_min, y_min)   # [gnd] L2
    return masking_nodes

def layer3_masking(result_data, x_min, y_min, masking_nodes):
    n, rows, cols = masking_nodes.shape

    # Via Masking
    r = math.ceil(V_L)
    circle_template = V_L_circle_template
    for i, (idx, row) in enumerate(result_data.iterrows()):
        mask_indices = np.where(np.arange(n) != i)[0]  # i번째 제외

        # Via2 Masking
        x, y = row['via2_x'], row['via2_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

        # Via3 Masking
        x, y = row['via3_x'], row['via3_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1
    
    masking_nodes = apply_gnd(masking_nodes, x_min, y_min)   # [gnd] L3
    return masking_nodes

def layer4_masking(pkg_candidate_data, result_data, x_min, y_min, masking_nodes): 
    n, rows, cols = masking_nodes.shape
    # Base/Dummy Bump Masking 
    r_P = math.ceil(P_L)
    circle_template_P = P_L_circle_template
    for idx, row in pkg_candidate_data.iterrows():
        x, y = row['bump_x'], row['bump_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT
        
        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_P)
        sub_template = circle_template_P[tx1:tx2, ty1:ty2]

        h, w = x2 - x1, y2 - y1
        for s_idx in range(n):
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    for i, (idx, row) in enumerate(result_data.iterrows()):
        mask_indices = np.where(np.arange(n) != i)[0]  # i번째 제외

        # Via3 Masking
        x, y = row['via3_x'], row['via3_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_V[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

        # PKG Bump Masking 해제
        x, y = row['bump_x_post'], row['bump_y_post']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_P)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_P[tx1:tx2, ty1:ty2]
        target_area[i][sub_template] = 0

    return masking_nodes

def layer1_masking_partial(origin_data, signals, x_min, y_min, masking_nodes, PR_upper_layer):
    n, rows, cols = masking_nodes.shape

    # Base/Dummy Bump Masking 
    r_B = math.ceil(B_L)
    circle_template_B = B_L_circle_template
    for idx, row in origin_data.iterrows():
        x, y = row['tsv_x'], row['tsv_y']
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT
        
        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_B)
        sub_template = circle_template_B[tx1:tx2, ty1:ty2]

        h, w = x2 - x1, y2 - y1
        for s_idx in range(n):
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[s_idx, x1 + r_idx, y1 + c_idx] = -1

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    for i, sig in enumerate(PR_upper_layer):
        mask_indices = np.where(np.arange(n) != i)[0]  # i번째 제외

        # Via1 Masking
        x, y = sig.via_coords[1]
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_V[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

        # Base Bump Masking 해제
        x, y = sig.via_coords[0]
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_B)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_B[tx1:tx2, ty1:ty2]
        target_area[i][sub_template] = 0

    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template
    # Route Masking
    for idx, sig in signals.items():
        if sig in PR_upper_layer:
            continue
        for x, y in sig.layer_routes[0]:
            x_idx = int((x - x_min) // UNIT)
            y_idx = int((y - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_L)
            sub_template = circle_template_L[tx1:tx2, ty1:ty2]
            h, w = x2 - x1, y2 - y1
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[:, x1 + r_idx, y1 + c_idx] = -1

    return masking_nodes

def layer2_masking_partial(signals, x_min, y_min, masking_nodes, PR_upper_layer):
    n, rows, cols = masking_nodes.shape

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    for i, sig in enumerate(PR_upper_layer):
        mask_indices = np.where(np.arange(n) != i)[0]  # i번째 제외

        # Via1 Masking
        x, y = sig.via_coords[1]
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_V[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

        # Via2 Masking
        x, y = sig.via_coords[2]
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_V[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template
    # Route Masking
    for idx, sig in signals.items():
        if sig in PR_upper_layer:
            continue
        for x, y in sig.layer_routes[1]:
            x_idx = int((x - x_min) // UNIT)
            y_idx = int((y - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_L)
            sub_template = circle_template_L[tx1:tx2, ty1:ty2]
            h, w = x2 - x1, y2 - y1
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[:, x1 + r_idx, y1 + c_idx] = -1

    masking_nodes = apply_gnd(masking_nodes, x_min, y_min)   # [gnd] L2
    return masking_nodes

def layer3_masking_partial(signals, x_min, y_min, masking_nodes, PR_upper_layer):
    n, rows, cols = masking_nodes.shape

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    for i, sig in enumerate(PR_upper_layer):
        mask_indices = np.where(np.arange(n) != i)[0]  # i번째 제외

        # Via2 Masking
        x, y = sig.via_coords[2]
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_V[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

        # Via3 Masking
        x, y = sig.via_coords[3]
        x_idx = (x - x_min) // UNIT
        y_idx = (y - y_min) // UNIT

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)
        
        # 영역 선택 및 마스킹
        target_area = masking_nodes[:, x1:x2, y1:y2]
        sub_template = circle_template_V[tx1:tx2, ty1:ty2]
        for s_idx in mask_indices:
            target_area[s_idx][sub_template] = -1

    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template
    # Route Masking
    for idx, sig in signals.items():
        if sig in PR_upper_layer:
            continue
        for x, y in sig.layer_routes[2]:
            x_idx = int((x - x_min) // UNIT)
            y_idx = int((y - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_L)
            sub_template = circle_template_L[tx1:tx2, ty1:ty2]
            h, w = x2 - x1, y2 - y1
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        masking_nodes[:, x1 + r_idx, y1 + c_idx] = -1

    masking_nodes = apply_gnd(masking_nodes, x_min, y_min)   # [gnd] L3
    return masking_nodes

# [revision 11/10] 자기 TSV/PKG 주변 마스크를 0으로 푸는 코드가 그 영역에 걸친 다른 신호의 배선·via 마스크까지
#   지우는 문제가 있었다. 해제 뒤에 다른 신호의 배선과 via를 다시 막는다.
def _remask_others(masking_node, signals, index, route_layer, via_idx, N, M, x_min, y_min):
    r_V = math.ceil(V_L)
    r_L = math.ceil(L_L)
    for idx, sig in signals.items():
        if idx == index:
            continue
        x_idx, y_idx = sig.via_coords[via_idx]
        x_idx = int((x_idx - x_min) // UNIT)
        y_idx = int((y_idx - y_min) // UNIT)
        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)
        masking_node[x1:x2, y1:y2][V_L_circle_template[tx1:tx2, ty1:ty2]] = -1
        route = sig.layer_routes[route_layer]
        if len(route) <= 1:
            continue
        for x, y in route:
            x_idx = int((x - x_min) // UNIT)
            y_idx = int((y - y_min) // UNIT)
            if not (0 <= x_idx < N and 0 <= y_idx < M):
                continue
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)
            masking_node[x1:x2, y1:y2][L_L_circle_template[tx1:tx2, ty1:ty2]] = -1
    return masking_node

def layer1_masking_single(signals, index, N, M, x_min, y_min, origin_data):
    masking_node = np.zeros((N, M), dtype=np.int8)

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    r_B = math.ceil(B_L)
    circle_template_B = B_L_circle_template
    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template

    for row in origin_data.itertuples():
        x_idx, y_idx = row.tsv_x, row.tsv_y
        x_idx = int((x_idx - x_min) // UNIT)
        y_idx = int((y_idx - y_min) // UNIT)

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_B)

        # 영역 선택 및 마스킹
        target_area = masking_node[x1:x2, y1:y2]
        target_area[circle_template_B[tx1:tx2, ty1:ty2]] = -1

    for idx, sig in signals.items():
        if idx != index:
            # masking via1
            x_idx, y_idx = sig.via_coords[1]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking route
            route = sig.layer_routes[0]
            if len(route) <= 1:
                continue
            for x, y in route:
                x_idx = int((x - x_min) // UNIT)
                y_idx = int((y - y_min) // UNIT)
                if not (0 <= x_idx < N and 0 <= y_idx < M):
                    continue

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1
        else:
            # Base masking 해제
            x_idx, y_idx = sig.via_coords[0]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_B)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_B[tx1:tx2, ty1:ty2]] = 0

    masking_node = _remask_others(masking_node, signals, index, 0, 1, N, M, x_min, y_min)  # [revision 11/10]
    return masking_node

def layer2_masking_single(signals, index, N, M, x_min, y_min):
    masking_node = np.zeros((N, M), dtype=np.int8)

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template

    for idx, sig in signals.items():
        if idx != index:
            # masking via1
            x_idx, y_idx = sig.via_coords[1]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking via2
            x_idx, y_idx = sig.via_coords[2]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking route
            route = sig.layer_routes[1]
            if len(route) <= 1:
                continue
            for x, y in route:
                x_idx = int((x - x_min) // UNIT)
                y_idx = int((y - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1

    masking_node = apply_gnd(masking_node, x_min, y_min)   # [gnd] L2
    return masking_node

def layer3_masking_single(signals, index, N, M, x_min, y_min):
    masking_node = np.zeros((N, M), dtype=np.int8)

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template

    for idx, sig in signals.items():
        if idx != index:
            # masking via2
            x_idx, y_idx = sig.via_coords[2]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking via3
            x_idx, y_idx = sig.via_coords[3]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking route
            route = sig.layer_routes[2]
            if len(route) <= 1:
                continue
            for x, y in route:
                x_idx = int((x - x_min) // UNIT)
                y_idx = int((y - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1

    masking_node = apply_gnd(masking_node, x_min, y_min)   # [gnd] L3
    return masking_node

def layer4_masking_single(signals, index, N, M, x_min, y_min, pkg_candidate_data):
    masking_node = np.zeros((N, M), dtype=np.int8)

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    r_P = math.ceil(P_L)
    circle_template_P = P_L_circle_template
    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template

    for row in pkg_candidate_data.itertuples():
        x_idx, y_idx = row.bump_x, row.bump_y
        x_idx = int((x_idx - x_min) // UNIT)
        y_idx = int((y_idx - y_min) // UNIT)

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_P)

        # 영역 선택 및 마스킹
        target_area = masking_node[x1:x2, y1:y2]
        target_area[circle_template_P[tx1:tx2, ty1:ty2]] = -1

    for idx, sig in signals.items():
        if idx != index:
            # masking via3
            x_idx, y_idx = sig.via_coords[3]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking route
            route = sig.layer_routes[3]
            if len(route) <= 1:
                continue
            for x, y in route:
                x_idx = int((x - x_min) // UNIT)
                y_idx = int((y - y_min) // UNIT)
                if not (0 <= x_idx < N and 0 <= y_idx < M):
                    continue

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1
        else:
            # PKG masking 해제
            x_idx, y_idx = sig.via_coords[4]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_P)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_P[tx1:tx2, ty1:ty2]] = 0

    masking_node = _remask_others(masking_node, signals, index, 3, 3, N, M, x_min, y_min)  # [revision 11/10]
    return masking_node

def masking_node_for_via(signals, i, N, M, x_min, y_min, pkg_candidate_data, origin_data, layer1, layer2):
    masking_node = np.zeros((N, M), dtype=np.int8)
    index = signals[i].idx

    r_V = math.ceil(V_V)
    circle_template_V = V_V_circle_template
    r_B = math.ceil(V_B)
    circle_template_B = V_B_circle_template
    r_P = math.ceil(V_P)
    circle_template_P = V_P_circle_template
    r_L = math.ceil(V_L)
    circle_template_L = V_L_circle_template

    # masking route
    for idx, sig in signals.items():
        if idx != index:
            for l in [layer1-1, layer2-1]:
                # masking route
                route = sig.layer_routes[l]
                if len(route) <= 1:
                    continue
                for x, y in route:
                    x_idx = int((x - x_min) // UNIT)
                    y_idx = int((y - y_min) // UNIT)

                    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                    # 영역 선택 및 마스킹
                    target_area = masking_node[x1:x2, y1:y2]
                    target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1
    
    if layer1 == 1 and layer2 == 2:
        # masking base & dummy bump
        for row in origin_data.itertuples():
            x_idx, y_idx = row.tsv_x, row.tsv_y
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_B)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_B[tx1:tx2, ty1:ty2]] = -1
        for idx, sig in signals.items():
            if idx != index:
                # masking via1
                x_idx, y_idx = sig.via_coords[1]
                x_idx = int((x_idx - x_min) // UNIT)
                y_idx = int((y_idx - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

                # masking via2
                x_idx, y_idx = sig.via_coords[2]
                x_idx = int((x_idx - x_min) // UNIT)
                y_idx = int((y_idx - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1
    elif layer1 == 2 and layer2 == 3:
        for idx, sig in signals.items():
            if idx != index:
                # masking via1
                x_idx, y_idx = sig.via_coords[1]
                x_idx = int((x_idx - x_min) // UNIT)
                y_idx = int((y_idx - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

                # masking via2
                x_idx, y_idx = sig.via_coords[2]
                x_idx = int((x_idx - x_min) // UNIT)
                y_idx = int((y_idx - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

                # masking via3
                x_idx, y_idx = sig.via_coords[3]
                x_idx = int((x_idx - x_min) // UNIT)
                y_idx = int((y_idx - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1
    elif layer1 == 3 and layer2 == 4:
        # masking pkg & dummy bump
        for row in pkg_candidate_data.itertuples():
            x_idx, y_idx = row.bump_x, row.bump_y
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_P)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_P[tx1:tx2, ty1:ty2]] = -1
        for idx, sig in signals.items():
            if idx != index:
                # masking via2
                x_idx, y_idx = sig.via_coords[2]
                x_idx = int((x_idx - x_min) // UNIT)
                y_idx = int((y_idx - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

                # masking via3
                x_idx, y_idx = sig.via_coords[3]
                x_idx = int((x_idx - x_min) // UNIT)
                y_idx = int((y_idx - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1
    
    masking_node = apply_gnd(masking_node, x_min, y_min, kind='V')   # [gnd] via1/2/3 는 모두 L2 또는 L3 에 걸림
    return masking_node

def layer1_via_masking_single(signals, index, N, M, x_min, y_min, origin_data):
    masking_node = np.zeros((N, M), dtype=np.int8)

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    r_B = math.ceil(B_L)
    circle_template_B = B_L_circle_template
    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template

    for row in origin_data.itertuples():
        x_idx, y_idx = row.tsv_x, row.tsv_y
        x_idx = int((x_idx - x_min) // UNIT)
        y_idx = int((y_idx - y_min) // UNIT)

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_B)

        # 영역 선택 및 마스킹
        target_area = masking_node[x1:x2, y1:y2]
        target_area[circle_template_B[tx1:tx2, ty1:ty2]] = -1

    for idx, sig in signals.items():
        if idx != index:
            # masking via1
            x_idx, y_idx = sig.via_coords[1]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking route
            route = sig.layer_routes[0]
            if len(route) <= 1:
                continue
            for x, y in route:
                x_idx = int((x - x_min) // UNIT)
                y_idx = int((y - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1
        else:
            # Base masking 해제
            x_idx, y_idx = sig.via_coords[0]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_B)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_B[tx1:tx2, ty1:ty2]] = 0

    return masking_node

def layer2_via_masking_single(signals, index, N, M, x_min, y_min): 
    masking_node = np.zeros((N, M), dtype=np.int8)

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template

    for idx, sig in signals.items():
        if idx != index:
            # masking via1
            x_idx, y_idx = sig.via_coords[1]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking via2
            x_idx, y_idx = sig.via_coords[2]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking route
            route = sig.layer_routes[1]
            if len(route) <= 1:
                continue
            for x, y in route:
                x_idx = int((x - x_min) // UNIT)
                y_idx = int((y - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1

    masking_node = apply_gnd(masking_node, x_min, y_min)   # [gnd] L2
    return masking_node

def layer3_via_masking_single(signals, index, N, M, x_min, y_min):
    masking_node = np.zeros((N, M), dtype=np.int8)

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template

    for idx, sig in signals.items():
        if idx != index:
            # masking via2
            x_idx, y_idx = sig.via_coords[2]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking via3
            x_idx, y_idx = sig.via_coords[3]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking route
            route = sig.layer_routes[1]
            if len(route) <= 1:
                continue
            for x, y in route:
                x_idx = int((x - x_min) // UNIT)
                y_idx = int((y - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1

    masking_node = apply_gnd(masking_node, x_min, y_min)   # [gnd] L3
    return masking_node

def layer4_via_masking_single(signals, index, N, M, x_min, y_min, pkg_candidate_data):
    masking_node = np.zeros((N, M), dtype=np.int8)

    r_V = math.ceil(V_L)
    circle_template_V = V_L_circle_template
    r_P = math.ceil(P_L)
    circle_template_P = P_L_circle_template
    r_L = math.ceil(L_L)
    circle_template_L = L_L_circle_template

    for row in pkg_candidate_data.itertuples():
        x_idx, y_idx = row.bump_x, row.bump_y
        x_idx = int((x_idx - x_min) // UNIT)
        y_idx = int((y_idx - y_min) // UNIT)

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_P)

        # 영역 선택 및 마스킹
        target_area = masking_node[x1:x2, y1:y2]
        target_area[circle_template_P[tx1:tx2, ty1:ty2]] = -1

    for idx, sig in signals.items():
        if idx != index:
            # masking via3
            x_idx, y_idx = sig.via_coords[3]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_V)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_V[tx1:tx2, ty1:ty2]] = -1

            # masking route
            route = sig.layer_routes[3]
            if len(route) <= 1:
                continue
            for x, y in route:
                x_idx = int((x - x_min) // UNIT)
                y_idx = int((y - y_min) // UNIT)

                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_L)

                # 영역 선택 및 마스킹
                target_area = masking_node[x1:x2, y1:y2]
                target_area[circle_template_L[tx1:tx2, ty1:ty2]] = -1
        else:
            # PKG masking 해제
            x_idx, y_idx = sig.via_coords[4]
            x_idx = int((x_idx - x_min) // UNIT)
            y_idx = int((y_idx - y_min) // UNIT)

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, x_idx, y_idx, r_P)

            # 영역 선택 및 마스킹
            target_area = masking_node[x1:x2, y1:y2]
            target_area[circle_template_P[tx1:tx2, ty1:ty2]] = 0

    return masking_node

def make_masking_nodes_last(origin_data, pkg_candidate_data, result_data, x_gridline, y_gridline, layer, x_min, y_min, signals):
    n, rows, cols = len(result_data), len(x_gridline), len(y_gridline)
    
    masking_nodes = np.zeros((n, rows, cols), dtype=np.int8)

    r_V, r_B, r_P, r_L = math.ceil(V_L), math.ceil(B_L), math.ceil(P_L), math.ceil(L_L)
    circle_template_V, circle_template_B, circle_template_P, circle_template_L = V_L_circle_template, B_L_circle_template, P_L_circle_template, L_L_circle_template
    if layer == 0:
        # Base/Dummy Bump Masking
        for idx, row in origin_data.iterrows():
            x, y = row['tsv_x'], row['tsv_y']
            x_idx = (x - x_min) // UNIT
            y_idx = (y - y_min) // UNIT

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_B)
            sub_template = circle_template_B[tx1:tx2, ty1:ty2]
            masking_nodes[:, x1:x2, y1:y2][:, sub_template] = -1

        for i, (idx, row) in enumerate(result_data.iterrows()):
            mask_indices = np.where(np.arange(n) != i)[0]

            # Via1 Masking
            x, y = row['via1_x'], row['via1_y']
            x_idx = (x - x_min) // UNIT
            y_idx = (y - y_min) // UNIT

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)

            sub_template = circle_template_V[tx1:tx2, ty1:ty2]
            target_area = masking_nodes[:, x1:x2, y1:y2]
            for s_idx in mask_indices:
                target_area[s_idx][sub_template] = -1

            # Route Masking
            for rx, ry in signals[idx].layer_routes[layer]:
                rx_idx, ry_idx = int((rx - x_min) // UNIT), int((ry - y_min) // UNIT)
                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, rx_idx, ry_idx, r_L)
                sub_template = circle_template_L[tx1:tx2, ty1:ty2]
                target_area = masking_nodes[:, x1:x2, y1:y2]
                for s_idx in mask_indices:
                    target_area[s_idx][sub_template] = -1
        
    elif layer == 1:
        for i, (idx, row) in enumerate(result_data.iterrows()):
            mask_indices = np.where(np.arange(n) != i)[0]

            # Via1 Masking
            x, y = row['via1_x'], row['via1_y']
            x_idx = (x - x_min) // UNIT
            y_idx = (y - y_min) // UNIT

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)

            sub_template = circle_template_V[tx1:tx2, ty1:ty2]
            target_area = masking_nodes[:, x1:x2, y1:y2]
            for s_idx in mask_indices:
                target_area[s_idx][sub_template] = -1 

            # Via2 Masking
            x, y = row['via2_x'], row['via2_y']
            x_idx = (x - x_min) // UNIT
            y_idx = (y - y_min) // UNIT

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)

            sub_template = circle_template_V[tx1:tx2, ty1:ty2]
            target_area = masking_nodes[:, x1:x2, y1:y2]
            for s_idx in mask_indices:
                target_area[s_idx][sub_template] = -1

            # Route Masking
            for rx, ry in signals[idx].layer_routes[layer]:
                rx_idx, ry_idx = int((rx - x_min) // UNIT), int((ry - y_min) // UNIT)
                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, rx_idx, ry_idx, r_L)
                sub_template = circle_template_L[tx1:tx2, ty1:ty2]
                target_area = masking_nodes[:, x1:x2, y1:y2]
                for s_idx in mask_indices:
                    target_area[s_idx][sub_template] = -1

    elif layer == 2:
        for i, (idx, row) in enumerate(result_data.iterrows()):
            mask_indices = np.where(np.arange(n) != i)[0]

            # Via1 Masking
            x, y = row['via2_x'], row['via2_y']
            x_idx = (x - x_min) // UNIT
            y_idx = (y - y_min) // UNIT

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)

            sub_template = circle_template_V[tx1:tx2, ty1:ty2]
            target_area = masking_nodes[:, x1:x2, y1:y2]
            for s_idx in mask_indices:
                target_area[s_idx][sub_template] = -1
                
            # Via2 Masking
            x, y = row['via3_x'], row['via3_y']
            x_idx = (x - x_min) // UNIT
            y_idx = (y - y_min) // UNIT

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)

            sub_template = circle_template_V[tx1:tx2, ty1:ty2]
            target_area = masking_nodes[:, x1:x2, y1:y2]
            for s_idx in mask_indices:
                target_area[s_idx][sub_template] = -1

            # Route Masking
            for rx, ry in signals[idx].layer_routes[layer]:
                rx_idx, ry_idx = int((rx - x_min) // UNIT), int((ry - y_min) // UNIT)
                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, rx_idx, ry_idx, r_L)
                sub_template = circle_template_L[tx1:tx2, ty1:ty2]
                target_area = masking_nodes[:, x1:x2, y1:y2]
                for s_idx in mask_indices:
                    target_area[s_idx][sub_template] = -1

    elif layer == 3:
        # PKG/Dummy Bump Masking
        for idx, row in pkg_candidate_data.iterrows():
            x, y = row['bump_x'], row['bump_y']
            x_idx = (x - x_min) // UNIT
            y_idx = (y - y_min) // UNIT

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_P)
            sub_template = circle_template_P[tx1:tx2, ty1:ty2]
            masking_nodes[:, x1:x2, y1:y2][:, sub_template] = -1

        for i, (idx, row) in enumerate(result_data.iterrows()):
            mask_indices = np.where(np.arange(n) != i)[0]

            # Via3 Masking
            x, y = row['via3_x'], row['via3_y']
            x_idx = (x - x_min) // UNIT
            y_idx = (y - y_min) // UNIT

            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_V)

            sub_template = circle_template_V[tx1:tx2, ty1:ty2]
            target_area = masking_nodes[:, x1:x2, y1:y2]
            for s_idx in mask_indices:
                target_area[s_idx][sub_template] = -1

            # Route Masking
            for rx, ry in signals[idx].layer_routes[layer]:
                rx_idx, ry_idx = int((rx - x_min) // UNIT), int((ry - y_min) // UNIT)
                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, rx_idx, ry_idx, r_L)
                sub_template = circle_template_L[tx1:tx2, ty1:ty2]
                target_area = masking_nodes[:, x1:x2, y1:y2]
                for s_idx in mask_indices:
                    target_area[s_idx][sub_template] = -1

    if layer in (1, 2):   # [gnd] 0-based: 1 = L2, 2 = L3
        masking_nodes = apply_gnd(masking_nodes, x_min, y_min)
    return masking_nodes



@njit(fastmath=True)
def heuristic(cx, cy, ex, ey):
    """휴리스틱 함수 (옥타일 거리)"""
    dx = abs(cx - ex)
    dy = abs(cy - ey)
    return max(dx, dy) + (SQRT2 - 1.0) * min(dx, dy)

@njit(fastmath=True)
def move(directions_dist, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, current_dist, cri_dist, G, previous):
    push_list = []
    for dx, dy, dist in directions_dist: 
        cx, cy = ux+dx, uy+dy  
        if cx < 0 or cx >= N or cy < 0 or cy >= M:
            continue
        if masking_node[cx, cy] < 0: # 마스킹 여부 확인 
            continue

        g = current_dist + dist
        h = heuristic(cx, cy, ex, ey)
        if g + h >= cri_dist: # 너무 긴 routing X
            continue

        if not((p_dx == dx and p_dy == dy) or (p_dx == 0 and p_dy == 0)): # 방향 전환
            g += T_PENALTY

        f = g + H_COST * h
        v = cx * M + cy
        if g < G[v]:
            G[v] = g
            previous[v] = u
            push_list.append((f, g, v, cx, cy, dx, dy))

    return push_list

@njit(fastmath=True, boundscheck=False)
def move_for_single_routing(directions_dist, p_dx, p_dy, u, ux, uy, ex, ey, N, M, current_dist, cri_dist, G, previous):
    push_list = []
    for dx, dy, dist in directions_dist: 
        cx, cy = ux+dx, uy+dy  
        if cx < 0 or cx >= N or cy < 0 or cy >= M:
            continue

        g = current_dist + dist
        h = heuristic(cx, cy, ex, ey)
        if g + h >= cri_dist: # 너무 긴 routing X
            continue

        if p_dx != dx or p_dy != dy: # 방향 전환
            g += T_PENALTY

        f = g + H_COST * h
        v = cx * M + cy
        if g < G[v]:
            G[v] = g
            previous[v] = u
            push_list.append((f, g, v, cx, cy, dx, dy))

    return push_list

@njit(fastmath=True, boundscheck=False)
def move_for_direct_routing(directions_dist, p_dx, p_dy, u, ux, uy, ex, ey, N, M, current_dist, cri_dist, G, previous):
    push_list = []
    for dx, dy, dist in directions_dist: 
        cx, cy = ux+dx, uy+dy  
        if cx < 0 or cx >= N or cy < 0 or cy >= M:
            continue

        g = current_dist + dist
        h = heuristic(cx, cy, ex, ey)
        if g + h >= cri_dist: # 너무 긴 routing X
            continue

        if p_dx != dx or p_dy != dy: # 방향 전환
            g += T_PENALTY

        f = g + 100 * H_COST * h
        v = cx * M + cy
        if g < G[v]:
            G[v] = g
            previous[v] = u
            push_list.append((f, g, v, cx, cy, dx, dy))

    return push_list

@njit(fastmath=True, boundscheck=False)
def move_far(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, cri_dist, G, previous):
    push_list = []
    for dx, dy, dist in directions_dist: 
        cx, cy = ux+dx, uy+dy  
        if (cx < 0 or cx >= N or cy < 0 or cy >= M) or (masking_node[cx, cy] < 0):
            continue

        new_d = d + dist
        h = heuristic(cx, cy, ex, ey)
        if new_d + h >= cri_dist: # 너무 긴 routing X
            continue
        
        new_g = g + dist
        if p_dx != dx or p_dy != dy: # 방향 전환
            new_g += T_PENALTY

        f = new_g + H_COST * h
        v = cx * M + cy
        if new_g < G[v]:
            G[v] = new_g
            previous[v] = u
            push_list.append((f, new_g, new_d, h, v, cx, cy, dx, dy))

    return push_list

def cal_3Wset(N, M):
    r = math.ceil(L_L)
    circle_template = L_L_circle_template

    set_W = [[] for i in range(N*M)]

    for i in range(N*M):
        W_i = []
        cx, cy = divmod(i, M)

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(N, M, cx, cy, r)

        sub_template = circle_template[tx1:tx2, ty1:ty2]

        h, w = x2 - x1, y2 - y1
        for r_idx in range(h):
            for c_idx in range(w):
                if sub_template[r_idx, c_idx]:
                    nx = x1 + r_idx
                    ny = y1 + c_idx
                    W_i.append(nx * M + ny)
        
        set_W[i] = W_i

    return set_W



def saving_result(signals, ver):
    file_name = f"./OutputFiles/result_ver{ver}.txt"
    with open(file_name, 'a', encoding='utf-8') as f:
        for idx, sig in signals.items():
            f.write(sig.netname)
            f.write('\n')
            layer = 1
            for layer_route in sig.layer_routes:
                if len(layer_route) == 0:
                    continue
                f.write(str(layer))
                f.write('\n')
                p_x, p_y = layer_route[0]
                for x, y in layer_route[1:]:
                    f.write(f"{p_x},{p_y} {x},{y}\n")
                    p_x, p_y = x, y
                layer += 1


def print_dist(signals):
    group_lengths = defaultdict(list)

    """print("\n🔍 [Group2 - 1300μm 미만 신호 상세 리포트]")
    print("-" * 50)
    print(f"{'Netname':<15} | {'Group':<8} | {'Total Dist (μm)':<15}")
    print("-" * 50)

    found_outliers = False
    for sig in signals.values():
        total_dist_um = sum(sig.dist) * UNIT
        group_lengths[sig.group].append(total_dist_um)

        # group2이면서 거리가 1300μm 미만인 신호만 필터링
        if sig.group == 'group2' and total_dist_um < 1300:
            print(f"{sig.netname:<15} | {sig.group:<8} | {total_dist_um:<15.2f}")
            print(sig.i, sig.idx)
            found_outliers = True

    if not found_outliers:
        print("조건에 해당하는 신호가 없습니다.")
    
    print("-" * 50)"""

    for sig in signals.values():
        group_lengths[sig.group].append(sum(sig.dist)*UNIT)

    print(f"\n{'Group':<8} | {'Min (μm)':<12} | {'Max (μm)':<12}")
    print("-" * 40)

    for group in sorted(group_lengths.keys()):
        lengths = group_lengths[group]
        if lengths:
            v_min = min(lengths)
            v_max = max(lengths)
            
            # 소수점 둘째 자리까지 출력 (정렬 맞춤)
            print(f"{group:<8} | {v_min:<12.2f} | {v_max:<12.2f}")
        else:
            print(f"{group:<8} | {'데이터 없음':<30}")