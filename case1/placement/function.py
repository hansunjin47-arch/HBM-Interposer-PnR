from setting import *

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
        self.heuristics = float(param_dict['heuristics'])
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
    if g2_data.empty: # group2가 없으면 기준 앵커가 없으므로 좌우 분할을 적용하지 않음
        return result_data, group_split_criteria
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

    if len(group_data) == 0: # group2가 없으면 밀집 구역 기준 자체가 없으므로 dense_signal 없음
        return dense_signal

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
        widen = 100
        while len(pkg_indices) == 0 and widen <= 1000:
            pkg_indices = np.where((base_via2_dist + OD_via2_pkg[idx, :] >= g_min - widen) & (base_via2_dist + OD_via2_pkg[idx, :] <= g_max))[0].tolist()
            widen += 100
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

def make_via1_eligibility_dict(result_data, available_via1_point, OD_base_via1_via2, OD_base_via1, parameter, via1_x_array, via1_y_array):
    eligibility_via1_dict = {}

    g1_max, g2_max, g3_max, g4_max, g5_max = parameter.g1_max, parameter.g2_max, parameter.g3_max, parameter.g4_max, parameter.g5_max
    beta2 = parameter.beta2
    s1, s2, s3, s4, s5 = parameter.skew_ratio_g1, parameter.skew_ratio_g2, parameter.skew_ratio_g3, parameter.skew_ratio_g4, parameter.skew_ratio_g5
    L1_max_g1, L1_max_g2, L1_max_g3, L1_max_g4, L1_max_g5 = parameter.L1_max_g1, parameter.L1_max_g2, parameter.L1_max_g3, parameter.L1_max_g4, parameter.L1_max_g5

    for idx, i in enumerate(result_data.index): # base idx
        group = result_data.loc[i, 'group']
        if group == "group1":
            g_min, g_max, L1_max = g1_max/(s1+beta2), g1_max, L1_max_g1
        elif group == "group2":
            g_min, g_max, L1_max = g2_max/(s2+beta2), g2_max, L1_max_g2
        elif group == "group3":
            g_min, g_max, L1_max = g3_max/(s3+beta2), g3_max, L1_max_g3
        elif group == "group4":
            g_min, g_max, L1_max = g4_max/(s4+beta2), g4_max, L1_max_g4
        elif group == "group5":
            g_min, g_max, L1_max = g5_max/(s5+beta2), g5_max, L1_max_g5

        row = result_data.loc[i]
        dx = abs(row["via2_x"] - row['bump_x_post'])
        dy = abs(row["via2_y"] - row['bump_y_post'])
        via2_pkg_dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)

        not_same_as_via2 = ~((via1_x_array == row['via2_x']) & (via1_y_array == row['via2_y']))

        # TABLE II L₂: total dist ∈ [y_g·α/(σ_g+β₂), y_g·α], L1 ≤ L1_max
        via1_indices = np.where((via2_pkg_dist + OD_base_via1_via2[idx, :] >= g_min) &
                                (via2_pkg_dist + OD_base_via1_via2[idx, :] <= g_max) &
                                (OD_base_via1[idx, :] <= L1_max) & not_same_as_via2)[0].tolist()

        # fallback: alpha가 너무 타이트해 total dist 상한 초과 시 L1_max만 적용
        if len(via1_indices) == 0:
            via1_indices = np.where((OD_base_via1[idx, :] <= L1_max) & not_same_as_via2)[0].tolist()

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

def make_via3_eligibility_dict(result_data, available_via3_point, OD_via2_via3_pkg, OD_via2_via3, parameter, via3_x_array, via3_y_array):
    eligibility_via3_dict = {}

    g1_max, g2_max, g3_max, g4_max, g5_max = parameter.g1_max, parameter.g2_max, parameter.g3_max, parameter.g4_max, parameter.g5_max
    beta3 = parameter.beta3
    s1, s2, s3, s4, s5 = parameter.skew_ratio_g1, parameter.skew_ratio_g2, parameter.skew_ratio_g3, parameter.skew_ratio_g4, parameter.skew_ratio_g5
    L3_max_g1, L3_max_g2, L3_max_g3, L3_max_g4, L3_max_g5 = parameter.L3_max_g1, parameter.L3_max_g2, parameter.L3_max_g3, parameter.L3_max_g4, parameter.L3_max_g5

    for idx, i in enumerate(result_data.index): # base idx
        group = result_data.loc[i, 'group']
        if group == "group1":
            g_min, g_max, L3_max = g1_max/(s1+beta3), g1_max, L3_max_g1
        elif group == "group2":
            g_min, g_max, L3_max = g2_max/(s2+beta3), g2_max, L3_max_g2
        elif group == "group3":
            g_min, g_max, L3_max = g3_max/(s3+beta3), g3_max, L3_max_g3
        elif group == "group4":
            g_min, g_max, L3_max = g4_max/(s4+beta3), g4_max, L3_max_g4
        elif group == "group5":
            g_min, g_max, L3_max = g5_max/(s5+beta3), g5_max, L3_max_g5

        row = result_data.loc[i]
        dx = abs(row["tsv_x"] - row['via1_x'])
        dy = abs(row["tsv_y"] - row['via1_y'])
        base_via1_via2_dist = max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)
        dx = abs(row["via1_x"] - row['via2_x'])
        dy = abs(row["via1_y"] - row['via2_y'])
        base_via1_via2_dist += max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy)

        # via3은 같은 신호의 via1/via2와 같은 좌표를 점유할 수 없음 (via-via overlap 금지, 신호 동일 여부와 무관).
        not_same_as_via1 = ~((via3_x_array == row['via1_x']) & (via3_y_array == row['via1_y']))
        not_same_as_via2 = ~((via3_x_array == row['via2_x']) & (via3_y_array == row['via2_y']))

        via3_indices = np.where((base_via1_via2_dist + OD_via2_via3_pkg[idx, :] >= g_min) & (base_via1_via2_dist + OD_via2_via3_pkg[idx, :] <= g_max) &
                                (OD_via2_via3[idx, :] <= L3_max) & not_same_as_via1 & not_same_as_via2)[0].tolist()

        # fallback 1: alpha가 너무 타이트해 total dist 상한 초과 시 L3_max만 적용
        if len(via3_indices) == 0:
            via3_indices = np.where((OD_via2_via3[idx, :] <= L3_max) & not_same_as_via1 & not_same_as_via2)[0].tolist()
        # fallback 2: L3_max도 초과 시 not_same 조건만 유지 (거리 무제약)
        if len(via3_indices) == 0:
            via3_indices = np.where(not_same_as_via1 & not_same_as_via2)[0].tolist()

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

def run_length_matching(result_data, weight_dict, x_gridline, y_gridline, nb_x_gridline, nb_y_gridline, mipgap, heuristics, timelimit):
    # PKG 후보
    available_pkg_point = make_patten_c(nb_x_gridline, nb_y_gridline)
    available_pkg_point = sorted(available_pkg_point)

    # --- Stage 1 ---
    result_data_123 = result_data[result_data['group'].isin(['group1','group2', 'group3'])].reset_index(drop=True)
    base_list_123 = result_data_123.index.tolist()

    OD_123 = make_base_pkg_OD(result_data_123, available_pkg_point, x_gridline, y_gridline)

    x_list_123, summary_123 = st_end_selection_weighted(available_pkg_point, base_list_123, OD_123, result_data_123, weight_dict, mipgap, heuristics, timelimit)

    used_pkg_indices = [int(val[0].split(',')[1]) for val in x_list_123]

    # --- Stage 2 ---
    available_pkg_point_45 = [p for p in available_pkg_point if p not in used_pkg_indices]

    result_data_45 = result_data[result_data['group'].isin(['group4','group5'])].reset_index(drop=True)
    base_list_45 = result_data_45.index.tolist()

    OD_45 = make_base_pkg_OD(result_data_45, available_pkg_point_45, x_gridline, y_gridline)

    x_list_45, summary_45 = st_end_selection_weighted(available_pkg_point_45, base_list_45, OD_45, result_data_45, weight_dict, mipgap, heuristics, timelimit)

    # --- 결과 통합 ---
    group_summary = {}
    group_summary.update(summary_123)
    group_summary.update(summary_45)

    group_max = {g: int(v['max']) for g, v in sorted(group_summary.items())}
    print("group_max:", group_max)

    return group_max, group_summary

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

def st_end_selection_weighted(available_end_point, base_list, OD_st_end, result_data, weight_dict, mipgap, heuristics, timelimit):
    total_start = time.time()

    print("⏳ [Step 0] 탐색 범위 최적화를 위한 사전 분석 중...")
    init_start = time.time()
    eligibility_init = generate_eligibility(OD_st_end, base_list, available_end_point)
    overall_max = get_hungarian_overall_max(available_end_point, base_list, eligibility_init, OD_st_end, result_data, weight_dict)
    eligibility_end_dict = generate_eligibility(OD_st_end, base_list, available_end_point, overall_max)
    print(f"✅ 탐색 범위 설정 완료 (Limit: {overall_max:.2f}um, 소요시간: {time.time() - init_start:.4f}s)")

    # 모델 초기화
    model = gp.Model("Group_Max_Minimization")
    model.Params.MIPGap = mipgap
    model.Params.Heuristics = heuristics
    model.Params.TimeLimit = timelimit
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