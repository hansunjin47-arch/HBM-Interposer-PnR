from new_function import *
from new_improve import *
from new_improve_final import *
import matplotlib.pyplot as plt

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

def get_hungarian_overall_max(available_end_point, base_list, eligibility_end_dict, OD_st_end, result_data):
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
    overall_max = get_hungarian_overall_max(available_end_point, base_list, eligibility_init, OD_st_end, result_data)
    eligibility_end_dict = generate_eligibility(OD_st_end, base_list, available_end_point, overall_max)
    print(f"✅ 탐색 범위 설정 완료 (Limit: {overall_max:.2f}um, 소요시간: {time.time() - init_start:.4f}s)")

    # 모델 초기화
    model = gp.Model("Group_Max_Minimization")
    model.Params.MIPGap = 0.01
    model.Params.Heuristics = 0.5
    model.Params.TimeLimit = 180
    xp.gurobi_params(model)  # [revision] Seed, Threads
    #model.Params.Cuts = 3
    #model.Params.Threads = 0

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

def radius_to_s(r: float) -> float:
    # 주어진 반지름 r(pt 단위)에 해당하는 scatter plot의 s 값 (면적 pt² 단위)을 반환
    return math.pi * (r ** 2)/50

if __name__ == '__main__':
    START = time.time()

    parameter_file_dir = './InputFiles/new_parameters.csv'                              # 파라미터 파일
    result_file_dir = './InputFiles/base_die_bump_250306.csv'                           # 배치 결과 파일
    pkg_candidate_file_dir = './InputFiles/pkg_bump_250306.csv'                         # PKG BUMP 후보군

    result_data = pd.read_csv(result_file_dir)
    result_data['tsv_y'] = [int(value) for value in round(result_data['tsv_y'], -1)] # BASE BUMP의 Y좌표 수정 (일의 자리에서 반올림)
    origin_data = copy.deepcopy(result_data)
    result_data = result_data[result_data['group'].isin(['group1', 'group2', 'group3', 'group4', 'group5'])].reset_index(drop=True) # 2025년 과제 - Signal만 사용

    pkg_candidate_data = pd.read_csv(pkg_candidate_file_dir)

    parameter = para(result_data, parameter_file_dir, pkg_candidate_data)
    
    output_file_dir = f'./OutputFiles/output(resistance)_ver{parameter.version}.csv'    # PKG & Via Placement 결과 파일
    BASE_x_unit = 55
    BASE_y_unit = 35

    # differential pair 제외
    result_data = result_data[~result_data['netname'].isin(parameter.excluded_signals)]
    ## 1ㄷ2 관계 제외
    for net_name in result_data['netname'].unique():
        subset_indices = result_data[result_data['netname'] == net_name].index.tolist()
        if len(subset_indices) != 1:
            result_data = result_data.drop(subset_indices[1:])
    #인덱스 초기화
    result_data = result_data.reset_index(drop=True)

    # 패턴을 고려하여 배치 가능한 PKG BUMP 후보군 생성 
    available_pkg_point = make_patten_c(parameter.nb_x_gridline, parameter.nb_y_gridline)
    available_pkg_point = sorted(available_pkg_point)

    # 필요한 list, dict 준비
    #base_list = result_data.index.tolist()
    weight_dict = {'group1': 1, 'group2': 0.1, 'group3': 0.01, 'group4': 0.0001, 'group5': 0.0001}
    #OD_base_pkg = make_base_pkg_OD(result_data, available_pkg_point, parameter.x_gridline, parameter.y_gridline)
    #x_list, group_summary = st_end_selection_weighted(available_pkg_point, base_list, OD_base_pkg, result_data, weight_dict)

    # --- [Step 1] Group 1, 2, 3 최적화 (우선순위 높음) ---
    print("\n🚀 [Stage 1] Group 1, 2, 3 최적화 시작...")
    result_data_123 = result_data[result_data['group'].isin(['group1', 'group2', 'group3'])].reset_index(drop=True)
    base_list_123 = result_data_123.index.tolist()
    # Group 1, 2, 3용 거리 행렬 생성
    OD_123 = make_base_pkg_OD(result_data_123, available_pkg_point, parameter.x_gridline, parameter.y_gridline)
    x_list_123, summary_123 = st_end_selection_weighted(available_pkg_point, base_list_123, OD_123, result_data_123, weight_dict)
    pkg_x_123, pkg_y_123 = [], []
    used_pkg_indices = []
    for val in x_list_123:
        pkg_pt = int(val[0].split(',')[1])
        used_pkg_indices.append(pkg_pt)
        px_idx, py_idx = get_coord(pkg_pt, parameter.nb_x_gridline)
        pkg_x_123.append(parameter.x_gridline[px_idx])
        pkg_y_123.append(parameter.y_gridline[py_idx])
    result_data_123['bump_x_post'] = pkg_x_123
    result_data_123['bump_y_post'] = pkg_y_123

    # --- [Step 2] 사용된 PKG 제외 및 데이터 준비 ---
    used_pkg_indices = [int(val[0].split(',')[1]) for val in x_list_123]
    available_pkg_point_45 = [p for p in available_pkg_point if p not in used_pkg_indices]
    print(f"✅ Stage 1 완료: {len(used_pkg_indices)}개 PKG 선점됨.")
    print(f"📦 Stage 2 가용 PKG: {len(available_pkg_point_45)}개")

    # --- [Step 3] Group 4, 5 최적화 (남은 PKG 사용) ---
    print("\n🚀 [Stage 2] Group 4, 5 최적화 시작...")
    result_data_45 = result_data[result_data['group'].isin(['group4', 'group5'])].reset_index(drop=True)
    base_list_45 = result_data_45.index.tolist()
    # Group 4, 5용 거리 행렬 생성 (필터링된 PKG 기준)
    OD_45 = make_base_pkg_OD(result_data_45, available_pkg_point_45, parameter.x_gridline, parameter.y_gridline)
    x_list_45, summary_45 = st_end_selection_weighted(available_pkg_point_45, base_list_45, OD_45, result_data_45, weight_dict)
    pkg_x_45, pkg_y_45 = [], []
    for val in x_list_45:
        pkg_pt = int(val[0].split(',')[1])
        px_idx, py_idx = get_coord(pkg_pt, parameter.nb_x_gridline)
        pkg_x_45.append(parameter.x_gridline[px_idx])
        pkg_y_45.append(parameter.y_gridline[py_idx])
    result_data_45['bump_x_post'] = pkg_x_45
    result_data_45['bump_y_post'] = pkg_y_45

    # --- [Step 4] 결과 통합 ---
    group_summary = {}
    group_summary.update(summary_123)
    group_summary.update(summary_45)

    print(f"✅ 매칭 완료: {len(x_list_123)+len(x_list_45)}개 신호 할당됨")
    print("\n📊 [그룹별 매칭 통계 - 정렬 완료]")
    print("-" * 60)
    print(f"{'Group':<10} | {'Min':>8} | {'Max':>8} | {'Avg':>8} | {'Count':>6}")
    print("-" * 60)

    for group in sorted(group_summary.keys()):
        data = group_summary[group]
        print(f"{group:<10} | {data['min']:8.1f} | {data['max']:8.1f} | {data['avg']:8.1f} | {data['count']:6d}")

    print("-" * 60)

    result_data = pd.concat([result_data_123, result_data_45]).reset_index(drop=True)
    result_data.to_csv(f"new_result_data_length_ver_1_0.csv", index=False)

    # 그래프 그리기
    fig, ax = plt.subplots(figsize=(30, 20))

    groups = ['group1', 'group2', 'group3', 'group4', 'group5']
    color_list = ["red", "blue", "orange", "purple", "turquoise"]

    for _, row in result_data[result_data["group"].isin(groups)].iterrows():
        plt.plot([row["tsv_x"], row["bump_x_post"]], [row["tsv_y"], row["bump_y_post"]], color='dimgray', linewidth=0.5, zorder=2)

    plt.scatter(pkg_candidate_data["bump_x"], pkg_candidate_data["bump_y"], color="lightgray", edgecolors="darkgray", linewidths=1, s=radius_to_s(25), marker='o', zorder=1)

    for i, group in enumerate(groups):
        subset = result_data[result_data["group"] == group]
        plt.scatter(subset["bump_x_post"], subset["bump_y_post"], color=color_list[i], edgecolors="darkgray", linewidths=1, s=radius_to_s(25), marker='o', zorder=3, alpha=0.5)

    for i, group in enumerate(groups):
        subset = result_data[result_data["group"] == group]
        plt.scatter(subset["tsv_x"], subset["tsv_y"], label=group, color=color_list[i], edgecolors="darkgray", linewidths=0.5, s=radius_to_s(12.5), marker='o', zorder=4)

    # 라벨 설정
    plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_aspect('equal')

    # 그래프 표시
    plt.savefig(f"./Plotting/length_matching_ver_1_0.png")