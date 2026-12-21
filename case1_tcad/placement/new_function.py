from new_setting import *

# [2026-11-23 gnd] L2-L3 ground via 격자 (리뷰어 "실무 제약" 대응 실험). 환경변수 HBM_GND_PITCH (μm, 없거나 0 이면 끔 = 원래 코드와 같음)
#   격자 = via2 후보 격자 사이 정중앙: x = x_min + p/2 + p*i, y = y_min + p/2 + p*j (x_min, y_min = PKG 후보 최소 좌표 = via 격자 원점)
#   ground via 는 L2-L3 를 잇는 via 로 가정 -> 신호 via1(L1-L2), via2(L2-L3), via3(L3-L4) 모두와 중심 거리 V_V(= via 지름 + 간격) 이상
#   via2 후보는 격자 사이 정중앙과 p*sqrt(2)/2 (p=100: 71 μm, p=50: 35 μm) 이상 떨어져 있어 거를 필요 없음. via1/via3 후보만 거름
import os as _os
GND_PITCH = int(float(_os.environ.get('HBM_GND_PITCH', '0') or 0))

def gnd_far(x, y, x0, y0):
    """(x, y) 가 가장 가까운 ground via 와 V_V 이상 떨어져 있으면 True (격자가 꺼져 있으면 항상 True)"""
    if GND_PITCH <= 0:
        return True
    h = GND_PITCH / 2.0
    gx = x0 + h + GND_PITCH * round((x - x0 - h) / GND_PITCH)
    gy = y0 + h + GND_PITCH * round((y - y0 - h) / GND_PITCH)
    return math.hypot(x - gx, y - gy) >= V_V

if GND_PITCH > 0:
    print(f'[gnd] ground via 격자 {GND_PITCH} um (L2-L3), via1/via3 후보에서 {V_V} um 안쪽 제외', flush=True)

class para:
    def __init__(self, result_data, parameter_file_dir, pkg_candidate_data):
        parameter_file = pd.read_csv(parameter_file_dir, encoding="cp949")
        param_dict = dict(zip(parameter_file['name'], parameter_file['value']))

        ## Basic setting
        # Version
        self.version = param_dict['version']
        # Grid
        self.UNIT = int(param_dict['UNIT'])
        self.PKG_x_unit = int(param_dict['PKG_x_unit'])
        self.PKG_y_unit = int(param_dict['PKG_y_unit'])
        self.BASE_x_unit = int(param_dict['BASE_x_unit'])
        self.BASE_y_unit = int(param_dict['BASE_y_unit'])
        self.x_min, self.x_max = pkg_candidate_data['bump_x'].min(), pkg_candidate_data['bump_x'].max()
        self.y_min, self.y_max = pkg_candidate_data['bump_y'].min(), pkg_candidate_data['bump_y'].max()
        self.via1_gap = int(param_dict['via1_gap'])
        self.via2_gap = int(param_dict['via2_gap'])
        self.via3_gap = int(param_dict['via3_gap'])
        self.x_gridline = sorted(pkg_candidate_data['bump_x'].unique())
        self.y_gridline = sorted(pkg_candidate_data['bump_y'].unique())
        """data = self.x_gridline
        gap = data[1] - data[0]
        print(f"이 리스트의 gap은 {gap}입니다.")
        gaps = set([data[i+1] - data[i] for i in range(len(data)-1)])
        print(f"모든 간격 리스트: {gaps}")
        data = self.y_gridline
        gap = data[1] - data[0]
        print(f"이 리스트의 gap은 {gap}입니다.")
        gaps = set([data[i+1] - data[i] for i in range(len(data)-1)])
        print(f"모든 간격 리스트: {gaps}")""" # PKG unit 구하는 방법
        self.nb_x_gridline = len(self.x_gridline)
        self.nb_y_gridline = len(self.y_gridline)
        self.N = len(np.arange(self.x_min, self.x_max + 1, self.UNIT))
        self.M = len(np.arange(self.y_min, self.y_max + 1, self.UNIT))
        self.via1_x_gridline = list(range(self.x_min, self.x_max, self.via1_gap))
        self.via1_y_gridline = list(range(self.y_min, self.y_max, self.via1_gap))
        self.via2_x_gridline = list(range(self.x_min, self.x_max, self.via2_gap))
        self.via2_y_gridline = list(range(self.y_min, self.y_max, self.via2_gap))
        self.via3_x_gridline = list(range(self.x_min, self.x_max, self.via3_gap))
        self.via3_y_gridline = list(range(self.y_min, self.y_max, self.via3_gap))
        self.nb_via1_x_gridline = len(self.via1_x_gridline)
        self.nb_via1_y_gridline = len(self.via1_y_gridline)
        self.nb_via2_x_gridline = len(self.via2_x_gridline)
        self.nb_via2_y_gridline = len(self.via2_y_gridline)
        self.nb_via3_x_gridline = len(self.via3_x_gridline)
        self.nb_via3_y_gridline = len(self.via3_y_gridline)
        # Math model
        self.MIPGAP = float(param_dict['MIPGAP'])
        self.timelimit = int(param_dict['timelimit'])
        # Others
        try:
            self.excluded_signals = ast.literal_eval(param_dict['excluded_signals'])
        except:
            self.excluded_signals = []
        if not isinstance(self.excluded_signals, list):
            self.excluded_signals = []
        
        ## Candidates
        # Length
        self.weight_dict = {'group1': float(param_dict['w1']), 'group2': float(param_dict['w2']), 'group3': float(param_dict['w3']),
                       'group4': float(param_dict['w4']), 'group5': float(param_dict['w5'])}
        #group_max = run_length_matching(result_data, weight_dict, self.x_gridline, self.y_gridline, self.nb_x_gridline, self.nb_y_gridline)
        self.alpha = float(param_dict['alpha'])
        self.beta1 = float(param_dict['beta1'])
        self.beta2 = float(param_dict['beta2'])
        self.beta3 = float(param_dict['beta3'])
        """self.g1_max = group_max['group1'] * self.alpha
        self.g2_max = group_max['group2'] * self.alpha
        self.g3_max = group_max['group3'] * self.alpha
        self.g4_max = group_max['group4'] * self.alpha
        self.g5_max = group_max['group5'] * self.alpha"""
        self.L1_max = float(param_dict['L1_max'])
        self.L3_max = float(param_dict['L3_max'])
        # Ratio
        self.short_ratio = float(param_dict['short_ratio'])
        self.long_ratio = float(param_dict['long_ratio'])
        self.skew_ratio_g1 = float(param_dict['skew_ratio_g1'])
        self.skew_ratio_g2 = float(param_dict['skew_ratio_g2'])
        self.skew_ratio_g3 = float(param_dict['skew_ratio_g3'])
        self.skew_ratio_g4 = float(param_dict['skew_ratio_g4'])
        self.skew_ratio_g5 = float(param_dict['skew_ratio_g5'])

        ## LNS
        # Iteration
        self.iteration = int(param_dict['iteration'])
        self.stop_iteration = int(param_dict['stop_iteration'])
        self.print_iteration = int(param_dict['print_iteration'])

        # Dist/Num
        self.neigh_box_size = float(param_dict['neigh_box_size'])
        self.destroy_dist1 = float(param_dict['destroy_dist1'])
        self.destroy_num1 = int(param_dict['destroy_num1'])
        self.destroy_dist2 = float(param_dict['destroy_dist2'])
        self.destroy_num2 = int(param_dict['destroy_num2'])
        self.greedy_repeat_run = int(param_dict['greedy_repeat_run'])
        # Obj
        self.a1 = float(param_dict['a1'])
        self.a2 = float(param_dict['a2'])
        self.a3 = float(param_dict['a3'])
        self.a4 = float(param_dict['a4'])
        self.b1 = float(param_dict['b1'])
        self.b2 = float(param_dict['b2'])
        self.c1 = float(param_dict['c1'])
        self.c2 = float(param_dict['c2'])
        self.d1 = float(param_dict['d1'])
        self.d2 = float(param_dict['d2'])

        

# [revision] 거리 범위를 만족하는 후보가 0개일 때: 범위를 가장 적게 벗어나는 후보 FALLBACK_K개를 고른다.
#            길이 제약(L1/L3)을 만족하는 후보가 있으면 그중에서 고른다. (Case 2~5 배치 코드의 완화 방식과 같은 취지)
FALLBACK_K = 20
def nearest_window_candidates(total_dist_arr, g_min, g_max, len_ok_mask, k=FALLBACK_K):
    viol = np.maximum(np.maximum(g_min - total_dist_arr, total_dist_arr - g_max), 0.0)
    pool = np.where(len_ok_mask)[0]
    if len(pool) == 0:
        pool = np.arange(len(total_dist_arr))
    order = pool[np.argsort(viol[pool], kind="stable")]
    sel = order[:k]
    print(f"   [revision] 거리 범위 완화: 후보 {len(sel)}개 선택, 범위 초과 최소 {viol[sel[0]]:.2f} (허용 {g_min:.2f}~{g_max:.2f})")
    return sel.tolist()

def get_coord(idx, nb_x_gridline):
    return idx % nb_x_gridline, idx // nb_x_gridline

def make_base_via2_OD(result_data, available_via2_point, via2_x_gridline, via2_y_gridline):
    base_x_array = result_data['tsv_x'].to_numpy()  # X 좌표
    base_y_array = result_data['tsv_y'].to_numpy()  # Y 좌표

    via2_x_array, via2_y_array = zip(*[get_coord(point, len(via2_x_gridline)) for point in available_via2_point])
    via2_x_array = np.array([via2_x_gridline[x] for x in via2_x_array])
    via2_y_array = np.array([via2_y_gridline[y] for y in via2_y_array])
    
    dx1 = np.abs(base_x_array[:, None] - via2_x_array[None, :])
    dy1 = np.abs(base_y_array[:, None] - via2_y_array[None, :])
    OD_base_via2 = np.maximum(dx1, dy1) + (np.sqrt(2) - 1) * np.minimum(dx1, dy1)
    return OD_base_via2, base_x_array, base_y_array, via2_x_array, via2_y_array

def make_group3(result_data, BASE_x_unit, BASE_y_unit):
    # DBSCAN을 사용하여 소그룹 생성
    eps = np.sqrt(BASE_x_unit**2 + BASE_y_unit**2) * 3  # Cluster를 구성하는 최소 거리
    min_samples = 1                                     # Cluster를 구성할 때 필요한 최소 데이터 포인터의 수
    sorted_group = sorted(result_data['group'].unique())
    for group in sorted_group:
        group_data = result_data[result_data['group'] == group][['tsv_x', 'tsv_y']].to_numpy()
        dbscan_model = DBSCAN(eps=eps, min_samples=min_samples)
        dbscan_model.fit(group_data)
        result_data.loc[result_data['group'] == group, 'group3'] = dbscan_model.labels_
    result_data['group3'] = result_data['group3'].astype(int) + 1

    # Group 1, 2: 기준선의 좌, 우에 해당하는 위치에 대한 초기화 (0:중립, 1:왼쪽, 2:오른쪽)
    result_data['position'] = 0
    group_split_criteria = {}
    g2_data = result_data[result_data['group'] == 'group2']
    for g3 in sorted(g2_data['group3'].unique()): 
        subset = g2_data[g2_data['group3'] == g3]
        subset_x_gridline = sorted(subset['tsv_x'].unique())

        # Subset에 포함되는 BASE BUMP의 x축 grid line의 개수가 짝수인 경우
        if len(subset_x_gridline) % 2 == 0: 
            criteria = int(len(subset_x_gridline) // 2)
            split_criteria = (subset_x_gridline[criteria - 1] + subset_x_gridline[criteria]) / 2
            group_split_criteria[f'group2-{g3}'] = split_criteria
        # Subset에 포함되는 BASE BUMP의 x축 grid line의 개수가 홀수인 경우
        else: 
            criteria = int(len(subset_x_gridline) // 2)
            split_criteria = subset_x_gridline[criteria]
            group_split_criteria[f'group2-{g3}'] = split_criteria

        for subset_idx in subset.index.tolist():
            if result_data.loc[subset_idx, 'tsv_x']  < split_criteria:
                result_data.loc[subset_idx, 'position'] = 1
            if result_data.loc[subset_idx, 'tsv_x']  > split_criteria:
                result_data.loc[subset_idx, 'position'] = 2
    g1_data = result_data[result_data['group'] == 'group1']
    for g3 in sorted(g1_data['group3'].unique()):
        subset = g1_data[g1_data['group3'] == g3]

        g1_center = subset[['tsv_x', 'tsv_y']].mean().to_numpy()
        #print(g2_center, g3)
        g1_center_x = g1_center[0]
            
        # 가장 가까운 group2 포인트 찾기
        g2_points = g2_data[['tsv_x', 'tsv_y']].to_numpy()
        dists = np.linalg.norm(g2_points - g1_center, axis=1)
        nearest_g2_idx = g2_data.index[np.argmin(dists)]
        nearest_g2_x = result_data.loc[nearest_g2_idx, 'tsv_x']
        group_split_criteria[f'group1-{g3}'] = nearest_g2_x

        if nearest_g2_x > g1_center_x:
            target_pos = 1  # group2이 오른쪽에 있음
        else:
            target_pos = 2  # group2이 왼쪽에 있음
            
        result_data.loc[subset.index, 'position'] = target_pos
 
    return result_data, group_split_criteria

def find_dense_regions(result_data, BASE_x_unit, BASE_y_unit):
    dense_signal = []

    group1_df = result_data.loc[result_data["group"] == "group1", ["tsv_x", "tsv_y"]]

    # group2 데이터만 선택
    mask = result_data["group"] == "group2"
    group_data = result_data.loc[mask, ["tsv_x", "tsv_y"]].to_numpy()

    # DBSCAN 적용
    eps = np.sqrt(BASE_x_unit**2 + BASE_y_unit**2) * 1.5
    min_samples = 1
    dbscan_model = DBSCAN(eps=eps, min_samples=min_samples)
    dbscan_model.fit(group_data)

    result_data.loc[mask, "dense_group"] = dbscan_model.labels_

    for dg in sorted(result_data.loc[mask, "dense_group"].unique()):
        subset = result_data.loc[mask & (result_data["dense_group"] == dg)]
        mean_x = subset["tsv_x"].mean()
        mean_y = subset["tsv_y"].mean()
        mean_point = np.array([mean_x, mean_y])

        cand = group1_df[np.abs(group1_df["tsv_y"] - mean_y) <= BASE_y_unit]

        if not cand.empty:
            dists = np.linalg.norm(cand.to_numpy() - mean_point, axis=1)
            min_dist = dists.min()

            if min_dist <= 500:
                dense_signal.extend(subset.index.tolist())

    result_data = result_data.drop(columns=['dense_group'])

    return dense_signal

def make_via2_eligibility_dict(result_data, dense_signal, available_via2_point, OD_base_via2, parameter):
    eligibility_via2_dict = {}

    g1_max, g2_max, g3_max, g4_max, g5_max = parameter.g1_max, parameter.g2_max, parameter.g3_max, parameter.g4_max, parameter.g5_max
    beta1 = parameter.beta1
    s1, s2, s3, s4, s5 = parameter.skew_ratio_g1, parameter.skew_ratio_g2, parameter.skew_ratio_g3, parameter.skew_ratio_g4, parameter.skew_ratio_g5
    short_ratio, long_ratio = parameter.short_ratio, parameter.long_ratio

    for idx, i in enumerate(result_data.index): # base idx
        group = result_data.loc[i, 'group']
        if group == "group1":
            g_min, g_max = g1_max/(s1+beta1), g1_max
        elif group == "group2":
            g_min, g_max = g2_max/(s2+beta1), g2_max
        elif group == "group3":
            g_min, g_max = g3_max/(s3+beta1), g3_max
        elif group == "group4":
            g_min, g_max = g4_max/(s4+beta1), g4_max
        elif group == "group5":
            g_min, g_max = g5_max/(s5+beta1), g5_max

        if i in dense_signal:
            ratio = short_ratio
        else:
            ratio = long_ratio

        via2_indices = np.where((OD_base_via2[idx, :] >= g_min*ratio) & ( OD_base_via2[idx, :] <= g_max*ratio))[0].tolist()
        eligibility_via2_dict[i] = [available_via2_point[j] for j in via2_indices]

    return eligibility_via2_dict

SOFT_BIG = 1e9      # [revision 2026-11-19 soft] 후보 밖 배정 1개당 비용 (후보 안 배정 비용 합보다 훨씬 큼)
SOFT_VIOL_W = 1e4   # [revision 2026-11-19 soft] 후보 밖 배정의 길이 범위 초과량(um) 가중치
SOFT_MID = 1e5      # [revision 2026-11-19 soft] 후보 밖이지만 직선거리로는 범위 안(via2 를 다시 고르면 됨)인 배정 1개당 비용

def make_pkg_violation(result_data, OD_via2_pkg, parameter, straight=None):
    """[revision 2026-11-19 soft] S2(via2-PKG): 신호 x PKG 후보마다 총 길이(base-via2-PKG)가 그룹 범위 [g_min, g_max] 를 벗어난 양(um)."""
    s = {f'group{g}': (getattr(parameter, f'g{g}_max'), getattr(parameter, f'skew_ratio_g{g}')) for g in range(1, 6)}
    V = np.zeros_like(OD_via2_pkg)
    for idx, i in enumerate(result_data.index):
        gmax, sk = s[result_data.loc[i, 'group']]
        gmin = gmax / (sk + parameter.beta1)
        row = result_data.loc[i]
        if straight is not None:   # base->PKG 직선(octile) 거리 기준: via2 는 S3 와 repair 에서 다시 고를 수 있으므로 달성 가능한 최소 길이로 판단
            V[idx, :] = np.maximum(straight[idx, :] - gmax, 0.0)   # 하한은 via2 우회로 맞출 수 있으므로 상한 초과만
            continue
        else:
            dx, dy = abs(row['tsv_x'] - row['via2_x']), abs(row['tsv_y'] - row['via2_y'])
            tot = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy) + OD_via2_pkg[idx, :]
        V[idx, :] = np.maximum(np.maximum(gmin - tot, tot - gmax), 0.0)
    return V

def make_base_pkg_straight(result_data, available_pkg_point, parameter):
    """[revision 2026-11-19 soft] base(TSV) -> PKG 후보 직선(octile) 거리 (신호 x PKG)."""
    npx = parameter.nb_x_gridline
    px = np.array([parameter.x_gridline[q % npx] for q in available_pkg_point], dtype=float)
    py = np.array([parameter.y_gridline[q // npx] for q in available_pkg_point], dtype=float)
    return _oct(result_data['tsv_x'].to_numpy(float)[:, None], result_data['tsv_y'].to_numpy(float)[:, None], px[None, :], py[None, :])

def _oct(ax, ay, bx, by):
    dx, dy = np.abs(ax - bx), np.abs(ay - by)
    return np.maximum(dx, dy) + (np.sqrt(2) - 1) * np.minimum(dx, dy)

def repair_out_of_window_s2(result_data, parameter, available_via2_point, available_pkg_point, dense_signal):
    """[revision 2026-11-19 soft] S2 후 총 길이(base-via2-PKG)가 그룹 범위 밖인 신호를 (빈 via2 격자점, 빈 PKG 후보) 조합으로 다시 배정.
       우선순위: 범위 초과량 최소 -> S1 구간 조건(base-via2 거리 비율) 만족 -> 총 길이 최소. 다른 신호는 건드리지 않음."""
    p = parameter
    nvx = p.nb_via2_x_gridline
    vx_all = np.array([p.via2_x_gridline[q % nvx] for q in available_via2_point], dtype=float)
    vy_all = np.array([p.via2_y_gridline[q // nvx] for q in available_via2_point], dtype=float)
    npx = p.nb_x_gridline
    px_all = np.array([p.x_gridline[q % npx] for q in available_pkg_point], dtype=float)
    py_all = np.array([p.y_gridline[q // npx] for q in available_pkg_point], dtype=float)
    for i in result_data.index:
        r = result_data.loc[i]
        g = int(str(r['group'])[-1])
        gmax = getattr(p, f'g{g}_max'); gmin = gmax / (getattr(p, f'skew_ratio_g{g}') + p.beta1)
        tot = float(_oct(r['tsv_x'], r['tsv_y'], r['via2_x'], r['via2_y']) + _oct(r['via2_x'], r['via2_y'], r['bump_x_post'], r['bump_y_post']))
        v0 = max(gmin - tot, tot - gmax, 0.0)
        if v0 <= 1e-6:
            continue
        others = result_data.drop(index=i)
        used_v = set(zip(others['via2_x'].astype(float), others['via2_y'].astype(float)))
        used_p = set(zip(others['bump_x_post'].astype(float), others['bump_y_post'].astype(float)))
        fv = np.array([(x, y) not in used_v for x, y in zip(vx_all, vy_all)])
        fp = np.array([(x, y) not in used_p for x, y in zip(px_all, py_all)])
        VX, VY, PX, PY = vx_all[fv], vy_all[fv], px_all[fp], py_all[fp]
        d1 = _oct(r['tsv_x'], r['tsv_y'], VX, VY)                             # (nv,)
        d2 = _oct(VX[:, None], VY[:, None], PX[None, :], PY[None, :])        # (nv, np)
        T = d1[:, None] + d2
        viol = np.maximum(np.maximum(gmin - T, T - gmax), 0.0)
        ratio = p.short_ratio if i in dense_signal else p.long_ratio
        seg_ok = ((d1 >= gmin * ratio) & (d1 <= gmax * ratio))[:, None]
        score = viol * 1e6 + (~seg_ok) * 1e3 + T * 1e-3
        a, b = np.unravel_index(np.argmin(score), score.shape)
        if viol[a, b] < v0 - 1e-6:
            print(f"   [revision soft] 범위 밖 신호 {i} 재배정: 초과 {v0:.2f} -> {viol[a, b]:.2f}, via2 ({r['via2_x']},{r['via2_y']}) -> ({VX[a]},{VY[a]}), "
                  f"PKG ({r['bump_x_post']},{r['bump_y_post']}) -> ({PX[b]},{PY[b]}), S1 구간 조건 {'만족' if seg_ok[a, 0] else '완화'}")
            result_data.loc[i, 'via2_x'], result_data.loc[i, 'via2_y'] = VX[a], VY[a]
            result_data.loc[i, 'bump_x_post'], result_data.loc[i, 'bump_y_post'] = PX[b], PY[b]
        else:
            print(f"   [revision soft] 범위 밖 신호 {i}: 빈 자리 조합으로는 개선 없음 (초과 {v0:.2f})")
        if viol[a, b] > 1e-6:
            result_data = _swap_repair(result_data, p, i, vx_all, vy_all, px_all, py_all, dense_signal)
    return result_data

def _best_free(result_data, p, i, vx_all, vy_all, px_all, py_all, dense_signal, extra_used_p=(), forced_p=None):
    """신호 i 의 (via2, PKG) 최선 조합 (빈 자리만). forced_p 가 있으면 PKG 는 그 자리로 고정. 반환 (viol, seg_ok, vx, vy, px, py)."""
    r = result_data.loc[i]
    g = int(str(r['group'])[-1])
    gmax = getattr(p, f'g{g}_max'); gmin = gmax / (getattr(p, f'skew_ratio_g{g}') + p.beta1)
    others = result_data.drop(index=i)
    used_v = set(zip(others['via2_x'].astype(float), others['via2_y'].astype(float)))
    used_p = set(zip(others['bump_x_post'].astype(float), others['bump_y_post'].astype(float))) | set(extra_used_p)
    fv = np.array([(x, y) not in used_v for x, y in zip(vx_all, vy_all)])
    VX, VY = vx_all[fv], vy_all[fv]
    if forced_p is not None:
        PX, PY = np.array([forced_p[0]], float), np.array([forced_p[1]], float)
    else:
        fp = np.array([(x, y) not in used_p for x, y in zip(px_all, py_all)])
        PX, PY = px_all[fp], py_all[fp]
    if len(VX) == 0 or len(PX) == 0:
        return None
    d1 = _oct(r['tsv_x'], r['tsv_y'], VX, VY)
    T = d1[:, None] + _oct(VX[:, None], VY[:, None], PX[None, :], PY[None, :])
    viol = np.maximum(np.maximum(gmin - T, T - gmax), 0.0)
    ratio = p.short_ratio if i in dense_signal else p.long_ratio
    seg_ok = ((d1 >= gmin * ratio) & (d1 <= gmax * ratio))[:, None]
    score = viol * 1e6 + (~seg_ok) * 1e3 + T * 1e-3
    a, b = np.unravel_index(np.argmin(score), score.shape)
    return float(viol[a, b]), bool(seg_ok[a, 0]), VX[a], VY[a], PX[b], PY[b]

def _swap_repair(result_data, p, i, vx_all, vy_all, px_all, py_all, dense_signal):
    """[revision 2026-11-19 soft] 1단계 교환: 신호 i 의 범위 안 PKG 를 쓰고 있는 신호 k 를 다른 빈 자리(범위 안)로 옮기고, 그 PKG 를 i 에 줌."""
    r = result_data.loc[i]
    g = int(str(r['group'])[-1])
    gmax = getattr(p, f'g{g}_max'); gmin = gmax / (getattr(p, f'skew_ratio_g{g}') + p.beta1)
    d = _oct(r['tsv_x'], r['tsv_y'], px_all, py_all)
    inw = [(x, y) for x, y, dd in zip(px_all, py_all, d) if dd <= gmax]   # base->PKG 직선거리가 상한 이하인 PKG 만 i 가 쓸 수 있음
    owner = {(float(x), float(y)): k for k, x, y in zip(result_data.index, result_data['bump_x_post'], result_data['bump_y_post']) if k != i}
    best = None
    for q in sorted(inw, key=lambda q: _oct(r['tsv_x'], r['tsv_y'], q[0], q[1])):
        k = owner.get((float(q[0]), float(q[1])))
        if k is None:
            continue
        mk = _best_free(result_data, p, k, vx_all, vy_all, px_all, py_all, dense_signal, extra_used_p=[q])   # k 를 q 이외 빈 자리로
        if mk is None or mk[0] > 1e-6:
            continue
        rd2 = result_data.copy()
        rd2.loc[k, ['via2_x', 'via2_y', 'bump_x_post', 'bump_y_post']] = [mk[2], mk[3], mk[4], mk[5]]
        mi = _best_free(rd2, p, i, vx_all, vy_all, px_all, py_all, dense_signal, forced_p=q)
        if mi is None or mi[0] > 1e-6:
            continue
        best = (k, q, mk, mi)
        break
    if best is None:
        print(f"   [revision soft] 범위 밖 신호 {i}: 1단계 교환으로도 개선 없음")
        return result_data
    k, q, mk, mi = best
    result_data.loc[k, ['via2_x', 'via2_y', 'bump_x_post', 'bump_y_post']] = [mk[2], mk[3], mk[4], mk[5]]
    result_data.loc[i, ['via2_x', 'via2_y', 'bump_x_post', 'bump_y_post']] = [mi[2], mi[3], mi[4], mi[5]]
    print(f"   [revision soft] 범위 밖 신호 {i}: 신호 {k} 를 다른 자리로 옮기고 PKG {q} 를 받음 -> 초과 0 "
          f"(S1 구간 조건 i {'만족' if mi[1] else '완화'}, k {'만족' if mk[1] else '완화'})")
    return result_data

def st_end_selection(available_end_point, base_list, eligibility_end_dict, OD_st_end, viol=None):
    # 1. 비용 행렬 초기화 (매우 큰 값으로 채움)
    # 신호(base_list) 수 x end(available_end_point) 수
    num_signals = len(base_list)
    num_pkgs = len(available_end_point)

    # [revision 2026-11-19 soft] 후보 밖 경로도 아주 큰 비용으로 열어 둠: SOFT_BIG + (길이 범위 초과량 x SOFT_VIOL_W) + 거리.
    #   헝가리안이 (1) 후보 밖 배정 수 최소 (2) 범위 초과량 최소 (3) 거리 최소 순으로 전체를 다시 맞춤.
    #   원래(1e9 고정 + 매칭 후 "가장 가까운 빈 위치")는 길이 범위를 보지 않고, 다른 신호를 옮겨 자리를 만들지도 못했음.
    cost_matrix = SOFT_BIG + np.asarray(OD_st_end, dtype=np.float64)
    if viol is not None:   # 초과량 0 인 후보 밖 경로(via2 만 다시 고르면 되는 경우)는 SOFT_MID 만 (후보 안보다 비싸지만 범위 초과보다 훨씬 쌈)
        va = np.asarray(viol, dtype=np.float64)
        cost_matrix = np.where(va > 1e-6, SOFT_BIG + SOFT_VIOL_W * va, SOFT_MID) + np.asarray(OD_st_end, dtype=np.float64)
    
    # 2. end 인덱스 매핑 (속도 최적화를 위해 미리 생성)
    end_to_idx = {end: idx for idx, end in enumerate(available_end_point)}
    
    # 3. 가용 범위(eligibility) 내의 비용만 채우기
    for i_idx, i_val in enumerate(base_list):
        if i_val in eligibility_end_dict:
            for j_val in eligibility_end_dict[i_val]:
                if j_val in end_to_idx:
                    j_idx = end_to_idx[j_val]
                    cost_matrix[i_idx, j_idx] = OD_st_end[i_idx, j_idx]

    # 4. 최적 할당(Matching) 수행
    # linear_sum_assignment는 최소 비용으로 1:1 매칭을 찾아줌
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # 5. 기존 코드와 동일한 x_list 형식으로 결과 반환
    x_list = []
    used_cols = set()
    unmatched = []
    n_mid = int(sum(1 for r, c in zip(row_ind, col_ind) if SOFT_MID * 0.5 <= cost_matrix[r, c] < 1e8))
    if n_mid:
        print(f"   [revision soft] 후보 밖이지만 직선거리로는 범위 안인 배정 {n_mid}개 (via2 다시 고름)")
    for r, c in zip(row_ind, col_ind):
        # 비용이 초기값(1e9)이 아닌 경우만 (실제 매칭된 경우만) 결과에 추가
        if cost_matrix[r, c] < 1e8:
            sig_name = base_list[r]
            end_name = available_end_point[c]
            # 기존 Gurobi 이름 형식 'x-이름,이름' 유지
            x_list.append((f'x-{sig_name},{end_name}', 1.0))
            used_cols.add(c)
        else:   # [revision 2026-11-19 soft] 후보 밖이지만 헝가리안이 고른 위치 그대로 사용
            v = 0.0 if viol is None else float(viol[r, c])
            print(f"   [revision soft] 후보 밖 배정 신호 {base_list[r]}: 길이 범위 초과 {v:.2f} (거리 {OD_st_end[r, c]:.2f})")
            x_list.append((f'x-{base_list[r]},{available_end_point[c]}', 1.0))
            used_cols.add(c)

    # [revision] 후보가 모두 다른 신호에 배정돼 매칭되지 못한 신호는 남은 위치 중 가장 가까운 곳에 배정 (신호 수 불일치로 멈추는 것 방지)
    for r in unmatched:
        free = [c for c in range(num_pkgs) if c not in used_cols]
        c = min(free, key=lambda cc: OD_st_end[r, cc])
        used_cols.add(c)
        print(f"   [revision] 매칭 실패 신호 {base_list[r]}: 가장 가까운 빈 위치에 배정 (거리 {OD_st_end[r, c]:.2f})")
        x_list.append((f'x-{base_list[r]},{available_end_point[c]}', 1.0))

    return x_list

def make_patten_c(nb_x_gridline, nb_y_gridline):
    result = []
    for x_idx in range(nb_x_gridline):
        for y_idx in range(nb_y_gridline-1, -1, -3):
            one_pkg_idx = x_idx + (y_idx * nb_x_gridline)
            two_pkg_idx = x_idx + ((y_idx - 1) * nb_x_gridline)
            three_pkg_idx = x_idx + ((y_idx - 2) * nb_x_gridline)

            if x_idx % 2 == 0:
                if y_idx >= 0:
                    result.append(one_pkg_idx)
                if y_idx - 1 >= 0:
                    result.append(two_pkg_idx)
            elif x_idx % 2 == 1:
                if y_idx - 1 >= 0:
                    result.append(two_pkg_idx)
                if y_idx - 2 >= 0:
                    result.append(three_pkg_idx)
    return result

def make_via2_pkg_OD(result_data, available_pkg_point, x_gridline, y_gridline):
    via2_x_array = result_data['via2_x'].to_numpy()  # X 좌표
    via2_y_array = result_data['via2_y'].to_numpy()  # Y 좌표

    pkg_x_array, pkg_y_array = zip(*[get_coord(point, len(x_gridline)) for point in available_pkg_point])
    pkg_x_array = np.array([x_gridline[x] for x in pkg_x_array])
    pkg_y_array = np.array([y_gridline[y] for y in pkg_y_array])
    
    dx1 = np.abs(via2_x_array[:, None] - pkg_x_array[None, :])
    dy1 = np.abs(via2_y_array[:, None] - pkg_y_array[None, :])
    OD_via2_pkg = np.maximum(dx1, dy1) + (np.sqrt(2) - 1) * np.minimum(dx1, dy1)
    return OD_via2_pkg, via2_x_array, via2_y_array, pkg_x_array, pkg_y_array

def make_pkg_eligibility_dict(result_data, available_pkg_point, OD_via2_pkg, parameter):
    eligibility_pkg_dict = {}

    g1_max, g2_max, g3_max, g4_max, g5_max = parameter.g1_max, parameter.g2_max, parameter.g3_max, parameter.g4_max, parameter.g5_max
    beta1 = parameter.beta1
    s1, s2, s3, s4, s5 = parameter.skew_ratio_g1, parameter.skew_ratio_g2, parameter.skew_ratio_g3, parameter.skew_ratio_g4, parameter.skew_ratio_g5

    for idx, i in enumerate(result_data.index): # base idx
        group = result_data.loc[i, 'group']
        if group == "group1":
            g_min, g_max = g1_max/(s1+beta1), g1_max
        elif group == "group2":
            g_min, g_max = g2_max/(s2+beta1), g2_max
        elif group == "group3":
            g_min, g_max = g3_max/(s3+beta1), g3_max
        elif group == "group4":
            g_min, g_max = g4_max/(s4+beta1), g4_max
        elif group == "group5":
            g_min, g_max = g5_max/(s5+beta1), g5_max

        row = result_data.loc[i]
        dx = abs(row["tsv_x"] - row["via2_x"])
        dy = abs(row["tsv_y"] - row["via2_y"])
        base_via2_dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)

        pkg_indices = np.where((base_via2_dist + OD_via2_pkg[idx, :] >= g_min) & (base_via2_dist + OD_via2_pkg[idx, :] <= g_max))[0].tolist()
        #if len(pkg_indices) == 0:
        #    pkg_indices = np.where((base_via2_dist + OD_via2_pkg[idx, :] >= g_min-100) & (base_via2_dist + OD_via2_pkg[idx, :] <= g_max))[0].tolist()
        eligibility_pkg_dict[i] = [available_pkg_point[j] for j in pkg_indices]


    return eligibility_pkg_dict

def make_base_via2_pkg_OD(result_data, available_via2_point, via2_x_gridline, via2_y_gridline):
    base_x_array = result_data['tsv_x'].to_numpy()  # X 좌표
    base_y_array = result_data['tsv_y'].to_numpy()  # Y 좌표

    via2_x_array, via2_y_array = zip(*[get_coord(point, len(via2_x_gridline)) for point in available_via2_point])
    via2_x_array = np.array([via2_x_gridline[x] for x in via2_x_array])
    via2_y_array = np.array([via2_y_gridline[y] for y in via2_y_array])

    pkg_x_array = result_data['bump_x_post'].to_numpy()  # X 좌표
    pkg_y_array = result_data['bump_y_post'].to_numpy()  # Y 좌표
    
    # base -> via2 거리 (Octile)
    dx1 = np.abs(base_x_array[:, None] - via2_x_array[None, :])
    dy1 = np.abs(base_y_array[:, None] - via2_y_array[None, :])
    dist_base_via2 = np.maximum(dx1, dy1) + (np.sqrt(2) - 1) * np.minimum(dx1, dy1)

    # via2 -> pkg 거리 (Octile)
    temp_dx2 = np.abs(via2_x_array[:, None] - pkg_x_array[None, :])
    temp_dy2 = np.abs(via2_y_array[:, None] - pkg_y_array[None, :])
    temp_dist_via2_pkg = np.maximum(temp_dx2, temp_dy2) + (np.sqrt(2) - 1) * np.minimum(temp_dx2, temp_dy2)

    # via2 -> pkg 거리 (Octile)
    dx2 = np.abs(via2_x_array[:, None] - pkg_x_array[None, :])
    dy2 = np.abs(via2_y_array[:, None] - pkg_y_array[None, :])
    dist_via2_pkg = np.maximum(dx2, dy2) + (np.sqrt(2) - 1) * np.minimum(dx2, dy2)

    # 전체 거리: base -> via2 -> pkg
    OD_base_via2_pkg = dist_base_via2 + temp_dist_via2_pkg.T
    OD_base_via2 = dist_base_via2
    OD_via2_pkg = dist_via2_pkg

    return OD_base_via2_pkg, OD_base_via2, OD_via2_pkg, via2_x_array, via2_y_array

def make_via2_eligibility_dict_final(result_data, dense_signal, available_via2_point, OD_base_via2_pkg, OD_base_via2, parameter):
    eligibility_via2_dict = {}

    g1_max, g2_max, g3_max, g4_max, g5_max = parameter.g1_max, parameter.g2_max, parameter.g3_max, parameter.g4_max, parameter.g5_max
    beta1 = parameter.beta1
    s1, s2, s3, s4, s5 = parameter.skew_ratio_g1, parameter.skew_ratio_g2, parameter.skew_ratio_g3, parameter.skew_ratio_g4, parameter.skew_ratio_g5
    short_ratio, long_ratio = parameter.short_ratio, parameter.long_ratio

    for idx, i in enumerate(result_data.index): # base idx
        group = result_data.loc[i, 'group']
        if group == "group1":
            g_min, g_max = g1_max/(s1+beta1), g1_max
        elif group == "group2":
            g_min, g_max = g2_max/(s2+beta1), g2_max
        elif group == "group3":
            g_min, g_max = g3_max/(s3+beta1), g3_max
        elif group == "group4":
            g_min, g_max = g4_max/(s4+beta1), g4_max
        elif group == "group5":
            g_min, g_max = g5_max/(s5+beta1), g5_max

        if i in dense_signal:
            ratio = short_ratio
        else:
            ratio = long_ratio

        via_indices1 = np.where((OD_base_via2_pkg[idx, :] >= g_min) & (OD_base_via2_pkg[idx, :] <= g_max))[0]
        via_indices2 = np.where((OD_base_via2[idx, :] >= g_min*ratio) & (OD_base_via2[idx, :] <= g_max*ratio))[0]
        via2_indices = list(set(via_indices1) & set(via_indices2))
        eligibility_via2_dict[i] = [available_via2_point[j] for j in via2_indices]

    return eligibility_via2_dict

def make_base_dummy_via2_avoid(origin_data, result_data, via1_x_gridline, via1_y_gridline, nb_via1_x_gridline, nb_via1_y_gridline):
    result = []

    tsv_coords = origin_data[['tsv_x', 'tsv_y']].values
    via2_coords = result_data[['via2_x', 'via2_y']].values

    for y_idx in range(nb_via1_y_gridline):
        for x_idx in range(nb_via1_x_gridline):
            x, y = via1_x_gridline[x_idx], via1_y_gridline[y_idx]

            dists1 = np.linalg.norm(tsv_coords - np.array([x, y]), axis=1)
            dists2 = np.linalg.norm(via2_coords - np.array([x, y]), axis=1)

            if np.all(dists1 >= V_B) and np.all(dists2 >= V_V) and gnd_far(x, y, via1_x_gridline[0], via1_y_gridline[0]):   # [gnd]
                result.append(x_idx + y_idx * nb_via1_x_gridline)

    return result

def make_via1_OD(result_data, available_via1_point, via1_x_gridline, via1_y_gridline):
    base_x_array = result_data['tsv_x'].to_numpy()  # X 좌표
    base_y_array = result_data['tsv_y'].to_numpy()  # Y 좌표

    via1_x_array, via1_y_array = zip(*[get_coord(point, len(via1_x_gridline)) for point in available_via1_point])
    via1_x_array = np.array([via1_x_gridline[x] for x in via1_x_array])
    via1_y_array = np.array([via1_y_gridline[y] for y in via1_y_array])

    via2_x_array = result_data['via2_x'].to_numpy()
    via2_y_array = result_data['via2_y'].to_numpy()
    
    # base -> via1 거리 (Octile)
    dx1 = np.abs(base_x_array[:, None] - via1_x_array[None, :])
    dy1 = np.abs(base_y_array[:, None] - via1_y_array[None, :])
    dist_base_via1 = np.maximum(dx1, dy1) + (np.sqrt(2) - 1) * np.minimum(dx1, dy1)

    # via1 -> via2 거리 (Octile)
    dx2 = np.abs(via1_x_array[:, None] - via2_x_array[None, :])
    dy2 = np.abs(via1_y_array[:, None] - via2_y_array[None, :])
    dist_via1_via2 = np.maximum(dx2, dy2) + (np.sqrt(2) - 1) * np.minimum(dx2, dy2)

    # 전체 거리: base -> via1 -> via2
    OD_base_via1_via2 = dist_base_via1 + dist_via1_via2.T
    OD_base_via1 = dist_base_via1

    return OD_base_via1_via2, OD_base_via1, base_x_array, base_y_array, via1_x_array, via1_y_array

def make_via1_eligibility_dict(result_data, available_via1_point, OD_base_via1_via2, OD_base_via1, parameter):
    eligibility_via1_dict = {}

    g1_max, g2_max, g3_max, g4_max, g5_max = parameter.g1_max, parameter.g2_max, parameter.g3_max, parameter.g4_max, parameter.g5_max
    beta2 = parameter.beta2
    s1, s2, s3, s4, s5 = parameter.skew_ratio_g1, parameter.skew_ratio_g2, parameter.skew_ratio_g3, parameter.skew_ratio_g4, parameter.skew_ratio_g5
    L1_max = parameter.L1_max

    for idx, i in enumerate(result_data.index): # base idx
        group = result_data.loc[i, 'group']
        if group == "group1":
            g_min, g_max = g1_max/(s1+beta2), g1_max
        elif group == "group2":
            g_min, g_max = g2_max/(s2+beta2), g2_max
        elif group == "group3":
            g_min, g_max = g3_max/(s3+beta2), g3_max
        elif group == "group4":
            g_min, g_max = g4_max/(s4+beta2), g4_max
        elif group == "group5":
            g_min, g_max = g5_max/(s5+beta2), g5_max

        row = result_data.loc[i]
        dx = abs(row["via2_x"] - row['bump_x_post'])
        dy = abs(row["via2_y"] - row['bump_y_post'])
        via2_pkg_dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)

        if row["out"] == "y":
            via1_indices = np.where((via2_pkg_dist + OD_base_via1_via2[idx, :] >= g_min) & (via2_pkg_dist + OD_base_via1_via2[idx, :] <= g_max) &
                                    (OD_base_via1[idx, :] <= L1_max))[0].tolist()
            limit_val = L1_max
        elif row["out"] == "n":
            via1_indices = np.where((via2_pkg_dist + OD_base_via1_via2[idx, :] >= g_min) & (via2_pkg_dist + OD_base_via1_via2[idx, :] <= g_max) &
                                    (OD_base_via1[idx, :] <= 100))[0].tolist()
            limit_val = 100
        #via1_indices = np.where((via2_pkg_dist + OD_base_via1_via2[idx, :] >= g_min) & (via2_pkg_dist + OD_base_via1_via2[idx, :] <= g_max) &
        #                        (OD_base_via1[idx, :] <= L1_max))[0].tolist()

        if len(via1_indices) == 0:
            print(f"\n🚨 [디버깅] Signal Index: {i} (Group: {group}, Out: {row['out']}) - 후보 0개 발생!")
            
            # 수치 확인을 위해 배열 계산 (예은님 로직과 동일)
            total_dist_arr = via2_pkg_dist + OD_base_via1_via2[idx, :]
            l1_dist_arr = OD_base_via1[idx, :]
            
            # 각 조건별 만족 여부
            cond_g_min = total_dist_arr >= g_min
            cond_g_max = total_dist_arr <= g_max
            cond_l1 = l1_dist_arr <= limit_val
            
            print(f"   🎯 [요구 조건]")
            print(f"      - Total Dist: {g_min:.2f} <= [거리] <= {g_max:.2f}")
            print(f"      - L1 Dist   : <= {limit_val}")
            
            print(f"   📊 [실제 데이터 범위]")
            print(f"      - Total Dist: Min {np.min(total_dist_arr):.2f} ~ Max {np.max(total_dist_arr):.2f}")
            print(f"      - L1 Dist   : Min {np.min(l1_dist_arr):.2f} ~ Max {np.max(l1_dist_arr):.2f}")
            
            print(f"   🔍 [조건별 통과 개수 (전체 후보 {len(available_via1_point)}개 중)]")
            print(f"      1) >= g_min 통과: {np.sum(cond_g_min)}개")
            print(f"      2) <= g_max 통과: {np.sum(cond_g_max)}개")
            print(f"      3) L1 조건 통과 : {np.sum(cond_l1)}개")
            print(f"      👉 Total Dist 조건(1번 & 2번) 교집합 만족: {np.sum(cond_g_min & cond_g_max)}개")
            print("-" * 60)

            via1_indices = np.where((via2_pkg_dist + OD_base_via1_via2[idx, :] >= g_min) & (via2_pkg_dist + OD_base_via1_via2[idx, :] <= g_max) &
                                    (OD_base_via1[idx, :] <= 200))[0].tolist()
            if len(via1_indices) == 0:  # [revision] 그래도 없으면 거리 범위를 가장 적게 벗어나는 후보로
                via1_indices = nearest_window_candidates(via2_pkg_dist + OD_base_via1_via2[idx, :], g_min, g_max, OD_base_via1[idx, :] <= 200)
        eligibility_via1_dict[i] = [available_via1_point[j] for j in via1_indices]

    return eligibility_via1_dict

def make_pkg_dummy_via2_avoid(pkg_candidate_data, result_data, via3_x_gridline, via3_y_gridline, nb_via3_x_gridline, nb_via3_y_gridline):
    result = []

    pkg_coords = pkg_candidate_data[['bump_x', 'bump_y']].values
    via2_coords = result_data[['via2_x', 'via2_y']].values

    for y_idx in range(nb_via3_y_gridline):
        for x_idx in range(nb_via3_x_gridline):
            x, y = via3_x_gridline[x_idx], via3_y_gridline[y_idx]

            dists1 = np.linalg.norm(pkg_coords - np.array([x, y]), axis=1)
            dists2 = np.linalg.norm(via2_coords - np.array([x, y]), axis=1)

            if np.all(dists1 >= V_P) and np.all(dists2 >= V_V) and gnd_far(x, y, via3_x_gridline[0], via3_y_gridline[0]):   # [gnd]
                result.append(x_idx + y_idx * nb_via3_x_gridline)

    return result

def make_via3_OD(result_data, available_via3_point, via3_x_gridline, via3_y_gridline):
    via2_x_array = result_data['via2_x'].to_numpy()  # X 좌표
    via2_y_array = result_data['via2_y'].to_numpy()  # Y 좌표

    via3_x_array, via3_y_array = zip(*[get_coord(point, len(via3_x_gridline)) for point in available_via3_point])
    via3_x_array = np.array([via3_x_gridline[x] for x in via3_x_array])
    via3_y_array = np.array([via3_y_gridline[y] for y in via3_y_array])

    pkg_x_array = result_data['bump_x_post'].to_numpy()
    pkg_y_array = result_data['bump_y_post'].to_numpy()
    
    # via2 -> via3 거리 (Octile)
    dx1 = np.abs(via2_x_array[:, None] - via3_x_array[None, :])
    dy1 = np.abs(via2_y_array[:, None] - via3_y_array[None, :])
    dist_via2_via3 = np.maximum(dx1, dy1) + (np.sqrt(2) - 1) * np.minimum(dx1, dy1)

    # via3 -> pkg 거리 (Octile)
    dx2 = np.abs(via3_x_array[:, None] - pkg_x_array[None, :])
    dy2 = np.abs(via3_y_array[:, None] - pkg_y_array[None, :])
    dist_via3_pkg = np.maximum(dx2, dy2) + (np.sqrt(2) - 1) * np.minimum(dx2, dy2)

    # 전체 거리: via2 -> via3 -> pkg
    OD_via2_via3_pkg = dist_via2_via3 + dist_via3_pkg.T
    OD_via2_via3 = dist_via2_via3

    return OD_via2_via3_pkg, OD_via2_via3, via2_x_array, via2_y_array, via3_x_array, via3_y_array

def make_via3_eligibility_dict(result_data, available_via3_point, OD_via2_via3_pkg, OD_via2_via3, parameter):
    eligibility_via3_dict = {}

    g1_max, g2_max, g3_max, g4_max, g5_max = parameter.g1_max, parameter.g2_max, parameter.g3_max, parameter.g4_max, parameter.g5_max
    beta3 = parameter.beta3
    s1, s2, s3, s4, s5 = parameter.skew_ratio_g1, parameter.skew_ratio_g2, parameter.skew_ratio_g3, parameter.skew_ratio_g4, parameter.skew_ratio_g5
    L3_max = parameter.L3_max

    for idx, i in enumerate(result_data.index): # base idx
        group = result_data.loc[i, 'group']
        if group == "group1":
            g_min, g_max = g1_max/(s1+beta3), g1_max
        elif group == "group2":
            g_min, g_max = g2_max/(s2+beta3), g2_max
        elif group == "group3":
            g_min, g_max = g3_max/(s3+beta3), g3_max
        elif group == "group4":
            g_min, g_max = g4_max/(s4+beta3), g4_max
        elif group == "group5":
            g_min, g_max = g5_max/(s5+beta3), g5_max

        row = result_data.loc[i]
        dx = abs(row["tsv_x"] - row['via1_x'])
        dy = abs(row["tsv_y"] - row['via1_y'])
        base_via1_via2_dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)
        dx = abs(row["via1_x"] - row['via2_x'])
        dy = abs(row["via1_y"] - row['via2_y'])
        base_via1_via2_dist += max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)

        via3_indices = np.where((base_via1_via2_dist + OD_via2_via3_pkg[idx, :] >= g_min) & (base_via1_via2_dist + OD_via2_via3_pkg[idx, :] <= g_max) &
                                (OD_via2_via3[idx, :] <= L3_max))[0].tolist()

        if len(via3_indices) == 0:
            print(f"\n🚨 [디버깅] Signal Index: {i} (Group: {group}, Out: {row['out']}) - 후보 0개 발생!")
            
            # 수치 확인을 위해 배열 계산 (예은님 로직과 동일)
            total_dist_arr = base_via1_via2_dist + OD_via2_via3_pkg[idx, :]
            l1_dist_arr = OD_via2_via3[idx, :]
            
            # 각 조건별 만족 여부
            cond_g_min = total_dist_arr >= g_min
            cond_g_max = total_dist_arr <= g_max
            cond_l1 = l1_dist_arr <= L3_max
            
            print(f"   🎯 [요구 조건]")
            print(f"      - Total Dist: {g_min:.2f} <= [거리] <= {g_max:.2f}")
            print(f"      - L3 Dist   : <= {L3_max}")
            
            print(f"   📊 [실제 데이터 범위]")
            print(f"      - Total Dist: Min {np.min(total_dist_arr):.2f} ~ Max {np.max(total_dist_arr):.2f}")
            print(f"      - L3 Dist   : Min {np.min(l1_dist_arr):.2f} ~ Max {np.max(l1_dist_arr):.2f}")
            
            print(f"   🔍 [조건별 통과 개수 (전체 후보 {len(available_via3_point)}개 중)]")
            print(f"      1) >= g_min 통과: {np.sum(cond_g_min)}개")
            print(f"      2) <= g_max 통과: {np.sum(cond_g_max)}개")
            print(f"      3) L3 조건 통과 : {np.sum(cond_l1)}개")
            print(f"      👉 Total Dist 조건(1번 & 2번) 교집합 만족: {np.sum(cond_g_min & cond_g_max)}개")
            print("-" * 60)
            via3_indices = nearest_window_candidates(total_dist_arr, g_min, g_max, cond_l1)  # [revision]
            
        eligibility_via3_dict[i] = [available_via3_point[j] for j in via3_indices]

    return eligibility_via3_dict

def find_out_regions(result_data):
    # DBSCAN을 사용하여 소그룹 생성
    eps = 125           # Cluster를 구성하는 최소 거리
    min_samples = 2     # Cluster를 구성할 때 필요한 최소 데이터 포인터의 수

    coord_data = result_data[['tsv_x', 'tsv_y']].to_numpy()
    dbscan_model = DBSCAN(eps=eps, min_samples=min_samples)
    dbscan_model.fit(coord_data)
    result_data['subgroup'] = dbscan_model.labels_
    result_data['subgroup'] = result_data['subgroup'].astype(int)

    # plotting
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(16, 16))
    cmap = plt.cm.get_cmap("nipy_spectral", result_data['subgroup'].nunique())
    for sg, group_df in result_data.groupby('subgroup'):
        color = cmap(sg) #"skyblue"#
        ax.scatter(group_df['tsv_x'], group_df['tsv_y'], color=color, s=20, label=f"Subgroup {sg}")
    ax.set_title("Subgroups sorted by crossing count")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(title="Subgroups", loc="center left", bbox_to_anchor=(1, 0.5))
    fig.subplots_adjust(right=0.8)
    plt.savefig(f"subgroups_plot.png", dpi=300, bbox_inches="tight")

    result_data['out'] = 'n'
    from scipy.spatial import ConvexHull
    for sg in result_data['subgroup'].unique():
        # 노이즈(-1)
        if sg == -1:
            sg_indices = result_data[result_data['subgroup'] == sg].index
            result_data.loc[sg_indices, 'out'] = 'y'

        sg_indices = result_data[result_data['subgroup'] == sg].index
        points = result_data.loc[sg_indices, ['tsv_x', 'tsv_y']].to_numpy()
        
        if len(points) >= 3:
            """# 1. Convex Hull로 꼭짓점 잡기
            try:
                hull = ConvexHull(points)
                result_data.loc[sg_indices[hull.vertices], 'out'] = 'y'
            except:
                result_data.loc[sg_indices, 'out'] = 'y'"""

            # 2. (핵심) 양 옆/위아래 끝단 점들 추가로 잡기
            sg_indices = result_data[result_data['subgroup'] == sg].index
            group_df = result_data.loc[sg_indices]
            
            # 해당 서브그룹 전체의 경계값(Bounding Box) 찾기
            min_x, max_x = group_df['tsv_x'].min(), group_df['tsv_x'].max()
            min_y, max_y = group_df['tsv_y'].min(), group_df['tsv_y'].max()
            
            # 1. 네 가지 경계선 중 하나라도 걸치는 점의 인덱스 찾기
            # (X가 최소/최대이거나, Y가 최소/최대인 점들)
            is_boundary = (
                (group_df['tsv_x'] == min_x) | 
                (group_df['tsv_x'] == max_x) | 
                (group_df['tsv_y'] == min_y) | 
                (group_df['tsv_y'] == max_y)
            )
            
            real_boundary_indices = group_df[is_boundary].index
            result_data.loc[real_boundary_indices, 'out'] = 'y'
            
        else:
            result_data.loc[sg_indices, 'out'] = 'y'

    out_df = result_data[result_data['out'] == 'y']
    ax.scatter(out_df['tsv_x'], out_df['tsv_y'], edgecolors='red', linewidths=1.5, facecolors='none', s=40)
    plt.savefig(f"subgroups_plot_.png", dpi=300, bbox_inches="tight")

def run_length_matching(result_data, weight_dict, x_gridline, y_gridline, nb_x_gridline, nb_y_gridline):
    # PKG 후보
    available_pkg_point = make_patten_c(nb_x_gridline, nb_y_gridline)
    available_pkg_point = sorted(available_pkg_point)

    # --- Stage 1 ---
    result_data_123 = result_data[result_data['group'].isin(['group1','group2', 'group3'])].reset_index(drop=True)
    base_list_123 = result_data_123.index.tolist()

    OD_123 = make_base_pkg_OD(result_data_123, available_pkg_point, x_gridline, y_gridline)

    x_list_123, summary_123 = st_end_selection_weighted(available_pkg_point, base_list_123, OD_123, result_data_123, weight_dict)

    used_pkg_indices = [int(val[0].split(',')[1]) for val in x_list_123]

    # --- Stage 2 ---
    available_pkg_point_45 = [p for p in available_pkg_point if p not in used_pkg_indices]

    result_data_45 = result_data[result_data['group'].isin(['group4','group5'])].reset_index(drop=True)
    base_list_45 = result_data_45.index.tolist()

    OD_45 = make_base_pkg_OD(result_data_45, available_pkg_point_45, x_gridline, y_gridline)

    x_list_45, summary_45 = st_end_selection_weighted(available_pkg_point_45, base_list_45, OD_45, result_data_45, weight_dict)

    # --- 결과 통합 ---
    group_summary = {}
    group_summary.update(summary_123)
    group_summary.update(summary_45)

    group_max = {g: int(v['max']) for g, v in sorted(group_summary.items())}
    print("group_max:", group_max)

    return group_max

def make_base_pkg_OD(result_data, available_pkg_point, x_gridline, y_gridline):
    base_x_array = result_data['tsv_x'].to_numpy()  # X 좌표
    base_y_array = result_data['tsv_y'].to_numpy()  # Y 좌표

    pkg_x_array, pkg_y_array = zip(*[get_coord(point, len(x_gridline)) for point in available_pkg_point])
    pkg_x_array = np.array([x_gridline[x] for x in pkg_x_array])
    pkg_y_array = np.array([y_gridline[y] for y in pkg_y_array])
    
    dx1 = np.abs(base_x_array[:, None] - pkg_x_array[None, :])
    dy1 = np.abs(base_y_array[:, None] - pkg_y_array[None, :])
    OD_base_pkg = np.maximum(dx1, dy1) + (np.sqrt(2) - 1) * np.minimum(dx1, dy1)
    return OD_base_pkg

def generate_eligibility(OD_matrix, base_list, end_list, g_max = 3000):
    eligibility_dict = {}
    for i, base_idx in enumerate(base_list):
        # g_max 이내에 있는 PKG들의 인덱스 추출
        valid_indices = np.where(OD_matrix[i, :] <= g_max)[0]
        # 해당 PKG들의 이름을 리스트로 저장
        eligibility_dict[base_idx] = [end_list[idx] for idx in valid_indices]
    return eligibility_dict

def get_hungarian_overall_max(available_end_point, base_list, eligibility_end_dict, OD_st_end, result_data, weight_dict):
    num_signals = len(base_list)
    num_pkgs = len(available_end_point)
    cost_matrix = np.full((num_signals, num_pkgs), 1e9)
    end_to_idx = {end: idx for idx, end in enumerate(available_end_point)}
    signal_to_group = result_data['group'].to_dict()

    # 1. 비용 행렬 채우기 (Weight 무시, 순수 거리)
    for i_idx, i_val in enumerate(base_list):
        if i_val in eligibility_end_dict:
            for j_val in eligibility_end_dict[i_val]:
                if j_val in end_to_idx:
                    j_idx = end_to_idx[j_val]
                    cost_matrix[i_idx, j_idx] = OD_st_end[i_idx, j_idx]

    # 2. 헝가리안 알고리즘 실행
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # 3. 초기 통계 계산용 데이터 수집
    initial_assignment = []
    init_group_stats = {}
    all_distances = [] # 전체 Max를 찾기 위한 리스트
    
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < 1e8:
            initial_assignment.append((r, c))
            real_dist = OD_st_end[r, c]
            all_distances.append(real_dist)
            
            group = signal_to_group.get(base_list[r], 'unknown')
            if group not in init_group_stats: init_group_stats[group] = []
            init_group_stats[group].append(real_dist)

    # 전체 Max 값 계산
    overall_max = max(all_distances) if all_distances else 0

    # 4. 초기 통계 출력 (Sorted)
    print("\n📍 [Initial Solution Stats - Hungarian (No Weight)]")
    print("-" * 60)
    print(f"{'Group':<10} | {'Min':>8} | {'Max':>8} | {'Avg':>8} | {'Count':>6}")
    print("-" * 60)
    for g in sorted(init_group_stats.keys()):
        d = init_group_stats[g]
        print(f"{g:<10} | {min(d):8.1f} | {max(d):8.1f} | {sum(d)/len(d):8.1f} | {len(d):6d}")
    print("-" * 60 + "\n")

    return overall_max

def st_end_selection_weighted(available_end_point, base_list, OD_st_end, result_data, weight_dict):
    total_start = time.time()

    print("⏳ [Step 0] 탐색 범위 최적화를 위한 사전 분석 중...")
    init_start = time.time()
    eligibility_init = generate_eligibility(OD_st_end, base_list, available_end_point)
    overall_max = get_hungarian_overall_max(available_end_point, base_list, eligibility_init, OD_st_end, result_data, weight_dict)
    eligibility_end_dict = generate_eligibility(OD_st_end, base_list, available_end_point, overall_max)
    print(f"✅ 탐색 범위 설정 완료 (Limit: {overall_max:.2f}um, 소요시간: {time.time() - init_start:.4f}s)")

    # 모델 초기화
    model = gp.Model("Group_Max_Minimization")
    model.Params.MIPGap = 0.01
    model.Params.Heuristics = 0.5
    model.Params.TimeLimit = 180
    xp.gurobi_params(model)  # [revision] Seed, Threads
    #model.Params.Seed = 42
    
    num_signals = len(base_list)
    num_pkgs = len(available_end_point)
    end_to_idx = {end: idx for idx, end in enumerate(available_end_point)}
    signal_to_group = result_data['group'].to_dict() 
    unique_groups = result_data['group'].unique()
    group_counts = result_data['group'].value_counts().to_dict()

    # 1. 변수 생성 단계
    step_start = time.time()
    x = {} 
    for i_idx, i_val in enumerate(base_list):
        if i_val in eligibility_end_dict:
            for j_val in eligibility_end_dict[i_val]:
                if j_val in end_to_idx:
                    j_idx = end_to_idx[j_val]
                    x[i_idx, j_idx] = model.addVar(vtype=GRB.BINARY, name=f"x_{i_val}_{j_val}")

    z_group = {g: model.addVar(vtype=GRB.CONTINUOUS, name=f"max_dist_{g}") for g in unique_groups}
    print(f"⏱️ [Step 1] 변수 생성 완료: {time.time() - step_start:.4f}s (변수 개수: {len(x)})")

    # 2. 제약 조건 추가 단계
    step_start = time.time()
    # (1) 1:1 매칭 제약
    for i_idx in range(num_signals):
        model.addConstr(gp.quicksum(x[i_idx, j_idx] for j_idx in range(num_pkgs) if (i_idx, j_idx) in x) == 1)
    for j_idx in range(num_pkgs):
        model.addConstr(gp.quicksum(x[i_idx, j_idx] for i_idx in range(num_signals) if (i_idx, j_idx) in x) <= 1)

    # (2) 그룹별 Max 거리 정의
    for (i_idx, j_idx), var in x.items():
        group_name = signal_to_group.get(base_list[i_idx])
        model.addConstr(z_group[group_name] >= OD_st_end[i_idx, j_idx] * var)
    print(f"⏱️ [Step 2] 제약 조건 추가 완료: {time.time() - step_start:.4f}s")

    # 3. 목적 함수 설정 및 최적화 실행 단계
    step_start = time.time()
    objective = gp.quicksum(z_group[g] * weight_dict.get(g, 1) * group_counts.get(g, 1) for g in unique_groups)
    model.setObjective(objective, GRB.MINIMIZE)
    
    print("🚀 Gurobi Optimizer 실행 중...")
    model.optimize()
    print(f"⏱️ [Step 3] 최적화(Solver) 완료: {time.time() - step_start:.4f}s")

    # 4. 결과 정리 및 통계 계산 단계
    step_start = time.time()
    x_list = []
    group_stats = {}
    
    if model.SolCount > 0:
        for (i_idx, j_idx), var in x.items():
            if var.x > 0.5:
                sig_name = base_list[i_idx]
                end_name = available_end_point[j_idx]
                real_dist = OD_st_end[i_idx, j_idx]
                x_list.append((f'x-{sig_name},{end_name}', 1.0))
                
                group = signal_to_group.get(sig_name)
                if group not in group_stats: group_stats[group] = []
                group_stats[group].append(real_dist)

        summary = {g: {'min': min(d), 'max': max(d), 'avg': sum(d)/len(d), 'count': len(d)} for g, d in group_stats.items()}
        
        print(f"⏱️ [Step 4] 결과 정리 완료: {time.time() - step_start:.4f}s")
        print(f"✅ 전체 소요 시간: {time.time() - total_start:.4f}s")
        return x_list, summary
    else:
        print(f"❌ 최적해를 찾지 못했습니다. Status: {model.status}")
        return [], {}