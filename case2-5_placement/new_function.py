from new_setting import *

class para:
    def __init__(self, result_data, parameter_file_dir):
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
        self.x_min, self.x_max = result_data['bump_x_post'].min() - 250*UNIT, result_data['bump_x_post'].max() + 250*UNIT
        self.y_min, self.y_max = result_data['bump_y_post'].min() - 250*UNIT, result_data['bump_y_post'].max() + 250*UNIT
        self.via1_gap = int(param_dict['via1_gap'])
        self.via2_gap = int(param_dict['via2_gap'])
        self.via3_gap = int(param_dict['via3_gap'])
        self.x_gridline = sorted(result_data['bump_x_post'].unique())
        self.y_gridline = sorted(result_data['bump_y_post'].unique())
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
        self.N = len(np.arange(self.y_min, self.y_max + 1, self.UNIT))
        #print("grid size", self.N, self.N)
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
        group_lengths = {g: [] for g in sorted(result_data['group'].unique())}
        for row in result_data.itertuples():
            cx, cy = row.tsv_x, row.tsv_y
            ex, ey = row.bump_x_post, row.bump_y_post
            h_dist = heuristic(cx, cy, ex, ey)
            group_lengths[row.group].append(h_dist)
        for g, lengths in group_lengths.items():
            g_min = min(lengths) if lengths else 0
            g_max = max(lengths) if lengths else 0
            
            # g가 'group1'이면 self.g1_min, self.g1_max 로 저장
            attr_prefix = g.replace('group', 'g') 
            setattr(self, f"{attr_prefix}_min", g_min)
            setattr(self, f"{attr_prefix}_max", g_max)

            print(f"{g}: min={g_min}, max={g_max}")

        self.alpha = float(param_dict['alpha'])
        self.beta1 = float(param_dict['beta1'])
        self.beta2 = float(param_dict['beta2'])
        self.beta3 = float(param_dict['beta3'])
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

        

@njit(fastmath=True)
def heuristic(cx, cy, ex, ey):
    """휴리스틱 함수 (옥타일 거리)"""
    dx = abs(cx - ex)
    dy = abs(cy - ey)
    return max(dx, dy) + OCT_CONST * min(dx, dy)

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

    g1_max = getattr(parameter, 'g1_max', 0) or 0
    g2_max = getattr(parameter, 'g2_max', 0) or 0
    g3_max = getattr(parameter, 'g3_max', 0) or 0
    g4_max = getattr(parameter, 'g4_max', 0) or 0
    g5_max = getattr(parameter, 'g5_max', 0) or 0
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

def st_end_selection(available_end_point, base_list, eligibility_end_dict, OD_st_end):
    # 1. 비용 행렬 초기화 (매우 큰 값으로 채움)
    # 신호(base_list) 수 x end(available_end_point) 수
    num_signals = len(base_list)
    num_pkgs = len(available_end_point)
    
    # 가용하지 않은 경로는 비용을 아주 크게(1e9) 설정하여 선택되지 않게 함
    cost_matrix = np.full((num_signals, num_pkgs), 1e9)
    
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
    for r, c in zip(row_ind, col_ind):
        # 비용이 초기값(1e9)이 아닌 경우만 (실제 매칭된 경우만) 결과에 추가
        if cost_matrix[r, c] < 1e8:
            sig_name = base_list[r]
            end_name = available_end_point[c]
            # 기존 Gurobi 이름 형식 'x-이름,이름' 유지
            x_list.append((f'x-{sig_name},{end_name}', 1.0))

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

    g1_max = getattr(parameter, 'g1_max', 0) or 0
    g2_max = getattr(parameter, 'g2_max', 0) or 0
    g3_max = getattr(parameter, 'g3_max', 0) or 0
    g4_max = getattr(parameter, 'g4_max', 0) or 0
    g5_max = getattr(parameter, 'g5_max', 0) or 0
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

    g1_max = getattr(parameter, 'g1_max', 0) or 0
    g2_max = getattr(parameter, 'g2_max', 0) or 0
    g3_max = getattr(parameter, 'g3_max', 0) or 0
    g4_max = getattr(parameter, 'g4_max', 0) or 0
    g5_max = getattr(parameter, 'g5_max', 0) or 0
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

        via_indices1 = np.where((OD_base_via2_pkg[idx, :] >= g_min - EPS) & (OD_base_via2_pkg[idx, :] <= g_max + EPS))[0]
        #via_indices2 = np.where((OD_base_via2[idx, :] >= g_min*ratio - EPS) & (OD_base_via2[idx, :] <= g_max*ratio + EPS))[0]
        via_indices2_1 = np.where((OD_base_via2[idx, :] >= g_min*short_ratio - EPS) & (OD_base_via2[idx, :] <= g_max*short_ratio + EPS))[0]
        via_indices2_2 = np.where((OD_base_via2[idx, :] >= g_min*long_ratio - EPS) & (OD_base_via2[idx, :] <= g_max*long_ratio + EPS))[0]
        #via2_indices = list(set(via_indices1) & set(via_indices2))
        via2_indices = list(set(via_indices1) & (set(via_indices2_1) | set(via_indices2_2)))
        eligibility_via2_dict[i] = [available_via2_point[j] for j in via2_indices]

        if len(via2_indices) == 0:
            """print(f"\n🚨 [디버깅] Signal Index: {i} (Group: {group}, Ratio: {ratio:.2f}) - 후보 0개!")
            print(f"   🎯 [요구 조건]")
            print(f"      - 관문1 (Total Dist) : {g_min:.1f} ~ {g_max:.1f}")
            print(f"      - 관문2 (Seg 1 Dist) : {g_min*ratio:.1f} ~ {g_max*ratio:.1f}")
            
            # 실제 데이터의 범위 확인
            tot_dist = OD_base_via2_pkg[idx, :]
            seg_dist = OD_base_via2[idx, :]
            print(f"   📊 [물리적 가능 범위]")
            print(f"      - Total Dist Min: {np.min(tot_dist):.1f}")
            print(f"      - Seg 1 Dist Min: {np.min(seg_dist):.1f}")
            
            print(f"   🔍 [조건별 통과 개수]")
            print(f"      - 관문1 단독 통과: {len(via_indices1)}개")
            print(f"      - 관문2 단독 통과: {len(via_indices2)}개")
            print("-" * 60)

            ratio = 0.7
            via_indices1 = np.where((OD_base_via2_pkg[idx, :] >= g_min - EPS) & (OD_base_via2_pkg[idx, :] <= g_max + EPS))[0]
            via_indices2 = np.where((OD_base_via2[idx, :] >= g_min*ratio - EPS) & (OD_base_via2[idx, :] <= g_max*ratio + EPS))[0]
            via2_indices = list(set(via_indices1) & set(via_indices2))"""
        eligibility_via2_dict[i] = [available_via2_point[j] for j in via2_indices]

    return eligibility_via2_dict

def make_base_dummy_via2_avoid(result_data, via1_x_gridline, via1_y_gridline, nb_via1_x_gridline, nb_via1_y_gridline):
    result = []

    tsv_coords = result_data[['tsv_x', 'tsv_y']].values
    via2_coords = result_data[['via2_x', 'via2_y']].values

    for y_idx in range(nb_via1_y_gridline):
        for x_idx in range(nb_via1_x_gridline):
            x, y = via1_x_gridline[x_idx], via1_y_gridline[y_idx]

            dists1 = np.linalg.norm(tsv_coords - np.array([x, y]), axis=1)
            dists2 = np.linalg.norm(via2_coords - np.array([x, y]), axis=1)

            if np.all(dists1 >= V_B) and np.all(dists2 >= V_V):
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

    g1_max = getattr(parameter, 'g1_max', 0) or 0
    g2_max = getattr(parameter, 'g2_max', 0) or 0
    g3_max = getattr(parameter, 'g3_max', 0) or 0
    g4_max = getattr(parameter, 'g4_max', 0) or 0
    g5_max = getattr(parameter, 'g5_max', 0) or 0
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
            via1_indices = np.where((via2_pkg_dist + OD_base_via1_via2[idx, :] >= g_min - EPS) & (via2_pkg_dist + OD_base_via1_via2[idx, :] <= g_max + EPS) &
                                    #(OD_base_via1[idx, :] >= (g_min - via2_pkg_dist)*0.5) & (OD_base_via1[idx, :] <= (g_max - via2_pkg_dist)*0.5) &
                                    (OD_base_via1[idx, :] <= L1_max + EPS))[0].tolist()
            limit_val = L1_max
        elif row["out"] == "n":
            via1_indices = np.where((via2_pkg_dist + OD_base_via1_via2[idx, :] >= g_min - EPS) & (via2_pkg_dist + OD_base_via1_via2[idx, :] <= g_max + EPS) &
                                    #(OD_base_via1[idx, :] <= (g_max - via2_pkg_dist)*0.5) & #(OD_base_via1[idx, :] >= (g_min - via2_pkg_dist)*0.5) & (OD_base_via1[idx, :] <= (g_max - via2_pkg_dist)*0.5) &
                                    (OD_base_via1[idx, :] <= 100 + EPS))[0].tolist()
            limit_val = 100

        if len(via1_indices) == 0:
            """print(f"\n🚨 [디버깅] Signal Index: {i} (Group: {group}, Out: {row['out']}) - 후보 0개 발생!")
            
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
            print("-" * 60)"""

            via1_indices = np.where((via2_pkg_dist + OD_base_via1_via2[idx, :] >= g_min) & (via2_pkg_dist + OD_base_via1_via2[idx, :] <= g_max) &
                                    (OD_base_via1[idx, :] <= 500))[0].tolist()
            
        eligibility_via1_dict[i] = [available_via1_point[j] for j in via1_indices]

    return eligibility_via1_dict

def make_pkg_dummy_via2_avoid(result_data, via3_x_gridline, via3_y_gridline, nb_via3_x_gridline, nb_via3_y_gridline):
    result = []

    pkg_coords = result_data[['bump_x_post', 'bump_y_post']].values
    via2_coords = result_data[['via2_x', 'via2_y']].values

    for y_idx in range(nb_via3_y_gridline):
        for x_idx in range(nb_via3_x_gridline):
            x, y = via3_x_gridline[x_idx], via3_y_gridline[y_idx]

            dists1 = np.linalg.norm(pkg_coords - np.array([x, y]), axis=1)
            dists2 = np.linalg.norm(via2_coords - np.array([x, y]), axis=1)

            if np.all(dists1 >= V_P) and np.all(dists2 >= V_V):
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

    g1_max = getattr(parameter, 'g1_max', 0) or 0
    g2_max = getattr(parameter, 'g2_max', 0) or 0
    g3_max = getattr(parameter, 'g3_max', 0) or 0
    g4_max = getattr(parameter, 'g4_max', 0) or 0
    g5_max = getattr(parameter, 'g5_max', 0) or 0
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

        via3_indices = np.where((base_via1_via2_dist + OD_via2_via3_pkg[idx, :] >= g_min - EPS) & (base_via1_via2_dist + OD_via2_via3_pkg[idx, :] <= g_max + EPS) &
                                #(OD_via2_via3[idx, :] >= (g_min - base_via1_via2_dist)*0.5) & (OD_via2_via3[idx, :] <= (g_max - base_via1_via2_dist)*0.5) &
                                (OD_via2_via3[idx, :] <= L3_max + EPS))[0].tolist()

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

            via3_indices = np.where((base_via1_via2_dist + OD_via2_via3_pkg[idx, :] >= g_min) & (base_via1_via2_dist + OD_via2_via3_pkg[idx, :] <= np.min(total_dist_arr)) &
                                    (OD_via2_via3[idx, :] <= L3_max))[0].tolist()            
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