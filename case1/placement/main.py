import os
import sys
import json
import yaml
sys.stdout.reconfigure(encoding='utf-8')  # function.py의 이모지 디버그 출력이 cp949 콘솔에서 깨지는 것 방지
sys.stderr.reconfigure(encoding='utf-8')
from function import *
from improve import *
from improve_final import *
from generator_io import load_generator_instance
from ground_via import load_ground_vias, filter_via_points

# rho/sigma가 None(=무제약)일 때 쓰는 "충분히 느슨한" 값.
# skew_ratio: 클수록 g_min이 0에 가까워져 거리 하한이 거의 사라짐.
# L_max: 클수록 해당 레이어 거리 상한이 거의 사라짐 (기존 CSV의 1000000 placeholder와 동일한 역할).
UNCONSTRAINED_SKEW_RATIO = 1000.0
UNCONSTRAINED_L_MAX = 1_000_000.0


def load_yaml_routing_cfg(difficulty, instance_dir, instance_name):
    """input_{difficulty}_{N}.yaml의 routing.sigma / routing.rho를 읽어온다 (N은 instance_name의 마지막 숫자)."""
    instance_num = instance_name.rsplit('_', 1)[-1]
    yaml_path = f'{instance_dir}/input_{difficulty}_{instance_num}.yaml'
    with open(yaml_path, 'r', encoding='utf-8', errors='replace') as f:
        raw = yaml.safe_load(f)
    rt = raw.get('routing', {})
    sigma = dict(rt.get('sigma', {}) or {})
    rho = dict(rt.get('rho', {}) or {})
    return sigma, rho


if __name__ == '__main__':
    START = time.time()

    DIFFICULTY = os.environ.get('DIFFICULTY', 'large')  # 'small' | 'medium' | 'large'
    INSTANCE_NAMES = {'small': 'instance_small_1', 'medium': 'instance_medium_1', 'large': 'instance_large_1',
                      'high': 'instance_high_1', 'case1': 'instance_case1_1'}  # high→large 폴더 rename 완료 전 임시 유지
    INSTANCE_NAME = os.environ.get('INSTANCE_NAME') or INSTANCE_NAMES.get(DIFFICULTY, f'instance_{DIFFICULTY}_1')  # 같은 tier의 여러 instance를 병렬 실행할 때 override

    OUTPUT_DIR = f'../4. 결과/{DIFFICULTY}'                                                # 난이도별 결과 저장 위치 (파일명에 version이 들어가서 instance별로 안 겹침)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    instance_dir = f'../../benchmark datasets/data/{DIFFICULTY}/{INSTANCE_NAME}'  # generator 인스턴스 폴더
    parameter_file_dir = os.environ.get('PLACEMENT_PARAM_FILE', f'./InputFiles/placement_parameters_{DIFFICULTY}.csv')  # 난이도별 파라미터 파일 (instance별 override 가능)

    result_data, pkg_candidate_data = load_generator_instance(instance_dir)
    ground_vias = load_ground_vias(instance_dir)  # ground_via.csv가 없으면 None (기존 동작과 동일)
    origin_data = copy.deepcopy(result_data)
    result_data = result_data[result_data['group'].isin(['group1', 'group2', 'group3', 'group4', 'group5'])].reset_index(drop=True) # signal만 사용 (dummy 제외)

    parameter = para(result_data, parameter_file_dir, pkg_candidate_data)
    parameter.version = os.path.basename(instance_dir.rstrip('/\\'))

    # input_{DIFFICULTY}.yaml의 sigma -> skew_ratio_gN = 1 + sigma_gN (CSV 하드코딩 값을 override)
    sigma_cfg, rho_cfg = load_yaml_routing_cfg(DIFFICULTY, instance_dir, INSTANCE_NAME)
    # SKEW_RATIOS="r1,r2,r3,r4,r5" 이면 yaml 대신 지정값 사용 (예: Case 1은 TCAD TABLE V 관측 skew)
    _skew_env = os.environ.get('SKEW_RATIOS')
    for gi in range(1, 6):
        if _skew_env:
            skew_ratio = float(_skew_env.split(',')[gi - 1])
        else:
            sigma_g = sigma_cfg.get(f'G{gi}')
            skew_ratio = (1.0 + sigma_g) if sigma_g is not None else UNCONSTRAINED_SKEW_RATIO
        setattr(parameter, f'skew_ratio_g{gi}', skew_ratio)
    print(f"⚙️  [yaml 연계] skew_ratio_g1~5 = {[getattr(parameter, f'skew_ratio_g{gi}') for gi in range(1, 6)]} (sigma={sigma_cfg})")

    # differential pair 제외
    result_data = result_data[~result_data['netname'].isin(parameter.excluded_signals)]
    ## 1ㄷ2 관계 제외
    for net_name in result_data['netname'].unique():
        subset_indices = result_data[result_data['netname'] == net_name].index.tolist()
        if len(subset_indices) != 1:
            result_data = result_data.drop(subset_indices[1:])
    #인덱스 초기화
    result_data = result_data.reset_index(drop=True)

    # 길이 조건 생성
    group_max, group_summary = run_length_matching(result_data, parameter.weight_dict, parameter.x_gridline, parameter.y_gridline, parameter.nb_x_gridline, parameter.nb_y_gridline, parameter.MIPGAP, parameter.heuristics, parameter.timelimit)
    parameter.g1_max = group_max.get('group1', 0) * parameter.alpha
    parameter.g2_max = group_max.get('group2', 0) * parameter.alpha
    parameter.g3_max = group_max.get('group3', 0) * parameter.alpha
    parameter.g4_max = group_max.get('group4', 0) * parameter.alpha
    parameter.g5_max = group_max.get('group5', 0) * parameter.alpha

    # input_{DIFFICULTY}.yaml의 rho_M1/rho_M3 -> L1_max/L3_max (그룹별로 정적 1회 계산)
    # rho_L = "전체 라우팅 길이 중 레이어 L이 차지하는 비율" 이라는 비율 지표를
    # 신호 단위 절대거리 cap(L1_max/L3_max)으로 근사: 신호 1개의 "총 거리"를 Hungarian
    # 무가중치 초기해의 그룹별 평균 거리(avg)로 대체한다. g1_max~g5_max와 동일하게
    # 그룹별로 따로 계산해야 그룹마다 스케일이 다른 문제(예: 그룹별 deflation 배율 차이)를
    # 반영할 수 있다 (population 가중평균 하나로 합치면 큰 그룹에 깔려 작은/큰 그룹 모두 왜곡됨).
    # LAYER_CAP_FROM_YAML=0 이면 위 근사를 쓰지 않고 원 논문 코드처럼 파라미터 CSV의 L1_max/L3_max 상수를 모든 그룹에 적용
    # (rho 준수 여부는 validator가 전체 길이 대비 비율로 검사)
    rho_m1, rho_m3 = rho_cfg.get('M1'), rho_cfg.get('M3')
    layer_cap_from_yaml = os.environ.get('LAYER_CAP_FROM_YAML', '1') != '0'
    for gi in range(1, 6):
        g_avg = group_summary.get(f'group{gi}', {}).get('avg', 0.0)
        if layer_cap_from_yaml:
            setattr(parameter, f'L1_max_g{gi}', (rho_m1 * g_avg) if rho_m1 is not None else UNCONSTRAINED_L_MAX)
            setattr(parameter, f'L3_max_g{gi}', (rho_m3 * g_avg) if rho_m3 is not None else UNCONSTRAINED_L_MAX)
        else:
            setattr(parameter, f'L1_max_g{gi}', parameter.L1_max)
            setattr(parameter, f'L3_max_g{gi}', parameter.L3_max)
    print(f"⚙️  [{'yaml 연계' if layer_cap_from_yaml else 'CSV 파라미터'}] rho_M1={rho_m1}, rho_M3={rho_m3} -> "
          f"L1_max(g1~g5)={[round(getattr(parameter, f'L1_max_g{gi}'), 2) for gi in range(1, 6)]}, "
          f"L3_max(g1~g5)={[round(getattr(parameter, f'L3_max_g{gi}'), 2) for gi in range(1, 6)]}")


    ## 1. Base-Via2 매칭 & 개선
    # Via2 후보군 생성
    available_via2_point = []
    for y in range(parameter.nb_via2_y_gridline):
        for x in range(parameter.nb_via2_x_gridline):
            available_via2_point.append(x + y * parameter.nb_via2_x_gridline)
    available_via2_point = filter_via_points(ground_vias, 2, available_via2_point, parameter.via2_x_gridline, parameter.via2_y_gridline, parameter.nb_via2_x_gridline)

    OD_base_via2, base_x_array, base_y_array, via2_x_array, via2_y_array = make_base_via2_OD(result_data, available_via2_point, parameter.via2_x_gridline, parameter.via2_y_gridline)
    
    result_data, group_split_criteria = make_group3(result_data, parameter.BASE_x_unit, parameter.BASE_y_unit)
    dense_signal = find_dense_regions(result_data, parameter.BASE_x_unit, parameter.BASE_y_unit)
    eligibility_via2_dict = make_via2_eligibility_dict(result_data, dense_signal, available_via2_point, OD_base_via2, parameter)

    lengths = [len(v) for v in eligibility_via2_dict.values()]

    if lengths:
        avg_len = sum(lengths) / len(lengths)
        max_len = max(lengths)
        min_len = min(lengths)
        
        print(f"평균 후보 개수: {avg_len:.2f}")
        print(f"최대 후보 개수: {max_len}")
        print(f"최소 후보 개수: {min_len}")

    # Base-Via2 매칭
    all_result = []
    x_list = st_end_selection(available_via2_point, result_data.index.tolist(), eligibility_via2_dict, OD_base_via2)

    for value in x_list:
        base, via2 = value[0].split('-')[1].split(',')
        base, via2 = int(base), int(via2)
        all_result.append((base, via2))
    all_result  = sorted(all_result, key=lambda x: x[0])

    via2_x = []
    via2_y = []
    for pair in sorted(all_result):
        via2 = pair[1]
        via2_x_idx, via2_y_idx = get_coord(via2, parameter.nb_via2_x_gridline)
        via2_x.append(parameter.via2_x_gridline[via2_x_idx])
        via2_y.append(parameter.via2_y_gridline[via2_y_idx])
    result_data['via2_x'] = via2_x
    result_data['via2_y'] = via2_y

    # Base-Via2 매칭 결과 improve
    matchs = []
    for idx, row in result_data.iterrows():
        base_x, base_y, via2_x, via2_y = row['tsv_x'], row['tsv_y'], row['via2_x'], row['via2_y']
        via2_x_idx, via2_y_idx = parameter.via2_x_gridline.index(via2_x), parameter.via2_y_gridline.index(via2_y)
        via2 = via2_x_idx + (via2_y_idx * parameter.nb_via2_x_gridline)
        match = Match(idx, via2, int(row['group'][-1]), check_partition(base_x, base_y), (base_x, base_y), (via2_x, via2_y), row['netname'])
        matchs.append(match)

    result = Result(matchs, base_x_array, base_y_array, via2_x_array, via2_y_array, available_via2_point, eligibility_via2_dict, parameter.iteration, parameter)
    
    print("count crossing:", result.cal_obj1(matchs))
    print("count direction conflict:", result.cal_obj2(matchs))
    print("count candidate:", result.cal_obj3(matchs))
    print("sum distance:", result.cal_obj4(matchs))
    print(f"{result.cal_obj1(matchs):.0f}/{result.cal_obj2(matchs):.0f}/{result.cal_obj3(matchs):.0f}/{result.cal_obj4(matchs):.0f} {result.obj:0.3f}")
    print("obj:", result.obj)
    start = time.time()
    best_obj, best_matchs, best_available_match_point = result.LNS()
    end = time.time()

    print(f"걸린 시간: {end - start:.4f}초")
    print("count crossing after lns:", result.cal_obj1(best_matchs))
    print("count direction conflict after lns:", result.cal_obj2(best_matchs))
    print("count candidate after lns:", result.cal_obj3(best_matchs))
    print("sum distance after lns:", result.cal_obj4(best_matchs))
    print("obj after lns:", result.cal_obj(best_matchs))
    print(f"{result.cal_obj1(best_matchs):.0f}/{result.cal_obj2(best_matchs):.0f}/{result.cal_obj3(best_matchs):.0f}/{result.cal_obj4(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

    for match in best_matchs:
        result_data.loc[match.st, 'via2_x'] = match.end_coor[0]
        result_data.loc[match.st, 'via2_y'] = match.end_coor[1]

    result_data.to_csv(f"{OUTPUT_DIR}/new_result_data_s1_ver{parameter.version}.csv", index=False)
    #result_data = pd.read_csv(f"{OUTPUT_DIR}/new_result_data_s1_ver{parameter.version}.csv")


    ## 2. Via2-PKG 매칭 & 개선
    # 패턴을 고려하여 배치 가능한 PKG BUMP 후보군 생성            
    available_pkg_point = make_patten_c(parameter.nb_x_gridline, parameter.nb_y_gridline)
    available_pkg_point = sorted(available_pkg_point)

    OD_via2_pkg, via2_x_array, via2_y_array, pkg_x_array, pkg_y_array = make_via2_pkg_OD(result_data, available_pkg_point, parameter.x_gridline, parameter.y_gridline)

    eligibility_pkg_dict = make_pkg_eligibility_dict(result_data, available_pkg_point, OD_via2_pkg, parameter)

    lengths = [len(v) for v in eligibility_pkg_dict.values()]

    if lengths:
        avg_len = sum(lengths) / len(lengths)
        max_len = max(lengths)
        min_len = min(lengths)
        
        print(f"평균 후보 개수: {avg_len:.2f}")
        print(f"최대 후보 개수: {max_len}")
        print(f"최소 후보 개수: {min_len}")

    zero_eligibility_keys = [k for k, v in eligibility_pkg_dict.items() if len(v) == 0]

    if zero_eligibility_keys:
        print(f"⚠️ 후보가 0개인 아이템 수: {len(zero_eligibility_keys)}개")
        print(f"대상 Key 리스트: {zero_eligibility_keys}")
        for z in zero_eligibility_keys:
            print(result_data.loc[z])
    
    all_result = []
    x_list = st_end_selection(available_pkg_point, result_data.index.tolist(), eligibility_pkg_dict, OD_via2_pkg)
    for value in x_list:
        base, pkg = value[0].split('-')[1].split(',')
        base, pkg = int(base), int(pkg)
        all_result.append((base, pkg))
    all_result  = sorted(all_result, key=lambda x: x[0])
    print(len(all_result))

    matched_bases = {res[0] for res in all_result}
    missing_bases = [idx for idx in result_data.index if idx not in matched_bases]

    print(f"누락된 base 개수: {len(missing_bases)}")
    print(f"누락된 base 목록: {missing_bases}")

    pkg_x = []
    pkg_y = []
    for pair in sorted(all_result):
        pkg = pair[1]
        pkg_x_idx, pkg_y_idx = get_coord(pkg, parameter.nb_x_gridline)
        pkg_x.append(parameter.x_gridline[pkg_x_idx])
        pkg_y.append(parameter.y_gridline[pkg_y_idx])
    result_data['bump_x_post'] = pkg_x
    result_data['bump_y_post'] = pkg_y

    # Via2-PKG 매칭 결과 improve
    matchs = []
    for idx, row in result_data.iterrows():
        base_x, base_y, via2_x, via2_y, pkg_x, pkg_y = row['tsv_x'], row['tsv_y'], row['via2_x'], row['via2_y'], row['bump_x_post'], row['bump_y_post']
        pkg_x_idx, pkg_y_idx = parameter.x_gridline.index(pkg_x), parameter.y_gridline.index(pkg_y)
        pkg = pkg_x_idx + (pkg_y_idx * parameter.nb_x_gridline)
        match = Match(idx, pkg, int(row['group'][-1]), check_partition(base_x, base_y), (via2_x, via2_y), (pkg_x, pkg_y), row['netname'])
        matchs.append(match)

    result = Result(matchs, via2_x_array, via2_y_array, pkg_x_array, pkg_y_array, available_pkg_point, eligibility_pkg_dict, parameter.iteration, parameter, a=0)

    print("count crossing:", result.cal_obj1(matchs))
    print("count direction conflict:", result.cal_obj2(matchs))
    print("sum distance:", result.cal_obj4(matchs))
    print(f"{result.cal_obj1(matchs):.0f}/{result.cal_obj2(matchs):.0f}/{result.cal_obj4(matchs):.0f} {result.obj:0.3f}")
    print("obj:", result.obj)
    start = time.time()
    best_obj, best_matchs, best_available_match_point = result.LNS()
    end = time.time()
    print(f"걸린 시간: {end - start:.4f}초")
    print("count crossing after lns:", result.cal_obj1(best_matchs))
    print("count direction conflict after lns:", result.cal_obj2(best_matchs))
    print("sum distance after lns:", result.cal_obj4(best_matchs))
    print("obj after lns:", result.cal_obj(best_matchs))
    print(f"{result.cal_obj1(best_matchs):.0f}/{result.cal_obj2(best_matchs):.0f}/{result.cal_obj4(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

    for match in best_matchs:
        result_data.loc[match.st, 'bump_x_post'] = match.end_coor[0]
        result_data.loc[match.st, 'bump_y_post'] = match.end_coor[1]

    result_data.to_csv(f"{OUTPUT_DIR}/new_result_data_s2_ver{parameter.version}.csv", index=False)
    result_data = pd.read_csv(f"{OUTPUT_DIR}/new_result_data_s2_ver{parameter.version}.csv")


    ## 3. Base-Via2-PKG 개선
    available_via2_point = []
    for y in range(parameter.nb_via2_y_gridline):
        for x in range(parameter.nb_via2_x_gridline):
            available_via2_point.append(x + y * parameter.nb_via2_x_gridline)
    available_via2_point = filter_via_points(ground_vias, 2, available_via2_point, parameter.via2_x_gridline, parameter.via2_y_gridline, parameter.nb_via2_x_gridline)

    result_data, group_split_criteria = make_group3(result_data, parameter.BASE_x_unit, parameter.BASE_y_unit)
    dense_signal = find_dense_regions(result_data, parameter.BASE_x_unit, parameter.BASE_y_unit)

    available_pkg_point = make_patten_c(parameter.nb_x_gridline, parameter.nb_y_gridline)
    available_pkg_point = sorted(available_pkg_point)
    
    for i in range(5):
        print(f"===================={i}====================")
        OD_base_via2_pkg, OD_base_via2, OD_via2_pkg, via2_x_array, via2_y_array = make_base_via2_pkg_OD(result_data, available_via2_point, parameter.via2_x_gridline, parameter.via2_y_gridline)

        eligibility_via2_dict = make_via2_eligibility_dict_final(result_data, dense_signal, available_via2_point, OD_base_via2_pkg, OD_base_via2, parameter)

        matchs = []
        for idx, row in result_data.iterrows():
            base_x, base_y, via2_x, via2_y, pkg_x, pkg_y = row['tsv_x'], row['tsv_y'], row['via2_x'], row['via2_y'], row['bump_x_post'], row['bump_y_post']
            via2_x_idx, via2_y_idx = parameter.via2_x_gridline.index(via2_x), parameter.via2_y_gridline.index(via2_y)
            via2 = via2_x_idx + (via2_y_idx * parameter.nb_via2_x_gridline)
            pkg_x_idx, pkg_y_idx = parameter.x_gridline.index(pkg_x), parameter.y_gridline.index(pkg_y)
            pkg = pkg_x_idx + (pkg_y_idx * parameter.nb_x_gridline)
            match = Match_final(idx, via2, pkg, int(row['group'][-1]), check_partition(base_x, base_y), (base_x, base_y), (via2_x, via2_y), (pkg_x, pkg_y), row['netname'])
            matchs.append(match)

        result = Result_final(matchs, via2_x_array, via2_y_array, available_via2_point, eligibility_via2_dict, parameter.iteration, parameter, step=1)

        print("count crossing (base-via):", result.cal_obj1_1(matchs))
        print("count crossing (via-pkg):", result.cal_obj1_2(matchs))
        print("count direction conflict (base-via):", result.cal_obj2_1(matchs))
        print("count direction conflict (via-pkg):", result.cal_obj2_2(matchs))
        print("sum distance (base-via):", result.cal_obj4_1(matchs))
        print("sum distance (via-base):", result.cal_obj4_2(matchs))
        print(f"{result.cal_obj1_1(matchs):.0f}/{result.cal_obj1_2(matchs):.0f}/{result.cal_obj2_1(matchs):.0f}/{result.cal_obj2_2(matchs):.0f}/{result.cal_obj4_1(matchs):.0f}/{result.cal_obj4_2(matchs):.0f} {result.obj:0.3f}")
        print("obj:", result.obj)
        start = time.time()
        best_obj, best_matchs, best_available_match_point = result.LNS()
        end = time.time()

        print(f"걸린 시간: {end - start:.4f}초")
        print("count crossing (base-via) after lns:", result.cal_obj1_1(best_matchs))
        print("count crossing (via-pkg) after lns:", result.cal_obj1_2(best_matchs))
        print("count direction conflict (base-via) after lns:", result.cal_obj2_1(best_matchs))
        print("count direction conflict (via-pkg) after lns:", result.cal_obj2_2(best_matchs))
        print("sum distance (base-via) after lns:", result.cal_obj4_1(best_matchs))
        print("sum distance (via-pkg) after lns:", result.cal_obj4_2(best_matchs))
        print("obj after lns:", result.cal_obj(best_matchs))
        print(f"{result.cal_obj1_1(best_matchs):.0f}/{result.cal_obj1_2(best_matchs):.0f}/{result.cal_obj2_1(best_matchs):.0f}/{result.cal_obj2_2(best_matchs):.0f}/{result.cal_obj4_1(best_matchs):.0f}/{result.cal_obj4_2(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

        for match in best_matchs:
            result_data.loc[match.st, 'via2_x'] = match.mid_coor[0]
            result_data.loc[match.st, 'via2_y'] = match.mid_coor[1]


        OD_via2_pkg, via2_x_array, via2_y_array, pkg_x_array, pkg_y_array = make_via2_pkg_OD(result_data, available_pkg_point, parameter.x_gridline, parameter.y_gridline)
        eligibility_pkg_dict = make_pkg_eligibility_dict(result_data, available_pkg_point, OD_via2_pkg, parameter)

        matchs = []
        for idx, row in result_data.iterrows():
            base_x, base_y, via2_x, via2_y, pkg_x, pkg_y = row['tsv_x'], row['tsv_y'], row['via2_x'], row['via2_y'], row['bump_x_post'], row['bump_y_post']
            pkg_x_idx, pkg_y_idx = parameter.x_gridline.index(pkg_x), parameter.y_gridline.index(pkg_y)
            pkg = pkg_x_idx + (pkg_y_idx * parameter.nb_x_gridline)
            match = Match(idx, pkg, int(row['group'][-1]), check_partition(base_x, base_y), (via2_x, via2_y), (pkg_x, pkg_y), row['netname'])
            matchs.append(match)

        result = Result(matchs, via2_x_array, via2_y_array, pkg_x_array, pkg_y_array, available_pkg_point, eligibility_pkg_dict, parameter.iteration, parameter, a=0)

        print("count crossing:", result.cal_obj1(matchs))
        print("count direction conflict:", result.cal_obj2(matchs))
        print("sum distance:", result.cal_obj4(matchs))
        print(f"{result.cal_obj1(matchs):.0f}/{result.cal_obj2(matchs):.0f}/{result.cal_obj4(matchs):.0f} {result.obj:0.3f}")

        print("obj:", result.obj)
        start = time.time()
        best_obj, best_matchs, best_available_match_point = result.LNS()
        end = time.time()
        print(f"걸린 시간: {end - start:.4f}초")
        print("count crossing after lns:", result.cal_obj1(best_matchs))
        print("count direction conflict after lns:", result.cal_obj2(best_matchs))
        print("sum distance after lns:", result.cal_obj4(best_matchs))
        print("obj after lns:", result.cal_obj(best_matchs))
        print(f"{result.cal_obj1(best_matchs):.0f}/{result.cal_obj2(best_matchs):.0f}/{result.cal_obj4(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

        for match in best_matchs:
            result_data.loc[match.st, 'bump_x_post'] = match.end_coor[0]
            result_data.loc[match.st, 'bump_y_post'] = match.end_coor[1]

    result_data.to_csv(f"{OUTPUT_DIR}/new_result_data_s3_ver{parameter.version}.csv", index=False)
    result_data = pd.read_csv(f"{OUTPUT_DIR}/new_result_data_s3_ver{parameter.version}.csv")


    find_out_regions(result_data)
    ## 4. Base-Via1-Via2 매칭 & 개선
    available_via1_point = make_base_dummy_via2_avoid(origin_data, result_data, parameter.via1_x_gridline, parameter.via1_y_gridline, parameter.nb_via1_x_gridline, parameter.nb_via1_y_gridline)
    available_via1_point = filter_via_points(ground_vias, 1, available_via1_point, parameter.via1_x_gridline, parameter.via1_y_gridline, parameter.nb_via1_x_gridline)

    OD_base_via1_via2, OD_base_via1, base_x_array, base_y_array, via1_x_array, via1_y_array = make_via1_OD(result_data, available_via1_point, parameter.via1_x_gridline, parameter.via1_y_gridline)
    eligibility_via1_dict = make_via1_eligibility_dict(result_data, available_via1_point, OD_base_via1_via2, OD_base_via1, parameter, via1_x_array, via1_y_array)

    # Base-Via1 매칭
    all_result = []
    x_list = st_end_selection(available_via1_point, result_data.index.tolist(), eligibility_via1_dict, OD_base_via1)

    for value in x_list:
        base, via1 = value[0].split('-')[1].split(',')
        base, via1 = int(base), int(via1)
        all_result.append((base, via1))
    all_result  = sorted(all_result, key=lambda x: x[0])

    via1_x = []
    via1_y = []
    for pair in sorted(all_result):
        via1 = pair[1]
        via1_x_idx, via1_y_idx = get_coord(via1, parameter.nb_via1_x_gridline)
        via1_x.append(parameter.via1_x_gridline[via1_x_idx])
        via1_y.append(parameter.via1_y_gridline[via1_y_idx])
    result_data['via1_x'] = via1_x
    result_data['via1_y'] = via1_y

    # Base-Via1-Via2 매칭 결과 improve
    matchs = []
    for idx, row in result_data.iterrows():
        base_x, base_y, via1_x, via1_y, via2_x, via2_y = row['tsv_x'], row['tsv_y'], row['via1_x'], row['via1_y'], row['via2_x'], row['via2_y']
        via1_x_idx, via1_y_idx = parameter.via1_x_gridline.index(via1_x), parameter.via1_y_gridline.index(via1_y)
        via1 = via1_x_idx + (via1_y_idx * parameter.nb_via1_x_gridline)
        via2_x_idx, via2_y_idx = parameter.via2_x_gridline.index(via2_x), parameter.via2_y_gridline.index(via2_y)
        via2 = via2_x_idx + (via2_y_idx * parameter.nb_via2_x_gridline)
        match = Match_final(idx, via1, via2, int(row['group'][-1]), check_partition(base_x, base_y), (base_x, base_y), (via1_x, via1_y), (via2_x, via2_y), row['netname'])
        matchs.append(match)

    result = Result_final(matchs, via1_x_array, via1_y_array, available_via1_point, eligibility_via1_dict, parameter.iteration, parameter, step=2)

    print("count crossing (base-via1):", result.cal_obj1_1(matchs))
    print("count crossing (via1-via2):", result.cal_obj1_2(matchs))
    print("count direction conflict (base-via1):", result.cal_obj2_1(matchs))
    print("count direction conflict (via1-via2):", result.cal_obj2_2(matchs))
    print("sum distance (base-via1):", result.cal_obj4_1(matchs))
    print("sum distance (via1-via2):", result.cal_obj4_2(matchs))
    print(f"{result.cal_obj1_1(matchs):.0f}/{result.cal_obj1_2(matchs):.0f}/{result.cal_obj2_1(matchs):.0f}/{result.cal_obj2_2(matchs):.0f}/{result.cal_obj4_1(matchs):.0f}/{result.cal_obj4_2(matchs):.0f} {result.obj:0.3f}")
    print("obj:", result.obj)
    start = time.time()
    best_obj, best_matchs, best_available_match_point = result.LNS()
    end = time.time()

    print(f"걸린 시간: {end - start:.4f}초")
    print("count crossing (base-via1) after lns:", result.cal_obj1_1(best_matchs))
    print("count crossing (via1-via2) after lns:", result.cal_obj1_2(best_matchs))
    print("count direction conflict (base-via1) after lns:", result.cal_obj2_1(best_matchs))
    print("count direction conflict (via1-via2) after lns:", result.cal_obj2_2(best_matchs))
    print("sum distance (base-via1) after lns:", result.cal_obj4_1(best_matchs))
    print("sum distance (via1-via2) after lns:", result.cal_obj4_2(best_matchs))
    print("obj after lns:", result.cal_obj(best_matchs))
    print(f"{result.cal_obj1_1(best_matchs):.0f}/{result.cal_obj1_2(best_matchs):.0f}/{result.cal_obj2_1(best_matchs):.0f}/{result.cal_obj2_2(best_matchs):.0f}/{result.cal_obj4_1(best_matchs):.0f}/{result.cal_obj4_2(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

    for match in best_matchs:
        result_data.loc[match.st, 'via1_x'] = match.mid_coor[0]
        result_data.loc[match.st, 'via1_y'] = match.mid_coor[1]

    result_data.to_csv(f"{OUTPUT_DIR}/new_result_data_s4_ver{parameter.version}.csv", index=False)
    result_data = pd.read_csv(f"{OUTPUT_DIR}/new_result_data_s4_ver{parameter.version}.csv")


    ## 5. Via2-Via3-PKG 매칭 & 개선
    available_via3_point = make_pkg_dummy_via2_avoid(pkg_candidate_data, result_data, parameter.via3_x_gridline, parameter.via3_y_gridline, parameter.nb_via3_x_gridline, parameter.nb_via3_y_gridline)
    available_via3_point = filter_via_points(ground_vias, 3, available_via3_point, parameter.via3_x_gridline, parameter.via3_y_gridline, parameter.nb_via3_x_gridline)

    OD_via2_via3_pkg, OD_via2_via3, via2_x_array, via2_y_array, via3_x_array, via3_y_array = make_via3_OD(result_data, available_via3_point, parameter.via3_x_gridline, parameter.via3_y_gridline)
    eligibility_via3_dict = make_via3_eligibility_dict(result_data, available_via3_point, OD_via2_via3_pkg, OD_via2_via3, parameter, via3_x_array, via3_y_array)

    # Via2-Via3 매칭
    all_result = []
    x_list = st_end_selection(available_via3_point, result_data.index.tolist(), eligibility_via3_dict, OD_via2_via3)

    for value in x_list:
        base, via3 = value[0].split('-')[1].split(',')
        base, via3 = int(base), int(via3)
        all_result.append((base, via3))
    all_result  = sorted(all_result, key=lambda x: x[0])

    via3_x = []
    via3_y = []
    for pair in sorted(all_result):
        via3 = pair[1]
        via3_x_idx, via3_y_idx = get_coord(via3, parameter.nb_via3_x_gridline)
        via3_x.append(parameter.via3_x_gridline[via3_x_idx])
        via3_y.append(parameter.via3_y_gridline[via3_y_idx])
    result_data['via3_x'] = via3_x
    result_data['via3_y'] = via3_y

    # Via2-Via3-PKG 매칭 결과 improve
    matchs = []
    for idx, row in result_data.iterrows():
        base_x, base_y, via2_x, via2_y, via3_x, via3_y, pkg_x, pkg_y = row['tsv_x'], row['tsv_y'], row['via2_x'], row['via2_y'], row['via3_x'], row['via3_y'], row['bump_x_post'], row['bump_y_post']
        via3_x_idx, via3_y_idx = parameter.via3_x_gridline.index(via3_x), parameter.via3_y_gridline.index(via3_y)
        via3 = via3_x_idx + (via3_y_idx * parameter.nb_via3_x_gridline)
        pkg_x_idx, pkg_y_idx = parameter.x_gridline.index(pkg_x), parameter.y_gridline.index(pkg_y)
        pkg = pkg_x_idx + (pkg_y_idx * parameter.nb_x_gridline)
        match = Match_final(idx, via3, pkg, int(row['group'][-1]), check_partition(base_x, base_y), (via2_x, via2_y), (via3_x, via3_y), (pkg_x, pkg_y), row['netname'])
        matchs.append(match)

    result = Result_final(matchs, via3_x_array, via3_y_array, available_via3_point, eligibility_via3_dict, parameter.iteration, parameter, step=3)

    print("count crossing (via2-via3):", result.cal_obj1_1(matchs))
    print("count crossing (via3-pkg):", result.cal_obj1_2(matchs))
    print("count direction conflict (via2-via3):", result.cal_obj2_1(matchs))
    print("count direction conflict (via3-pkg):", result.cal_obj2_2(matchs))
    print("sum distance (via2-via3):", result.cal_obj4_1(matchs))
    print("sum distance (via3-pkg):", result.cal_obj4_2(matchs))
    print(f"{result.cal_obj1_1(matchs):.0f}/{result.cal_obj1_2(matchs):.0f}/{result.cal_obj2_1(matchs):.0f}/{result.cal_obj2_2(matchs):.0f}/{result.cal_obj4_1(matchs):.0f}/{result.cal_obj4_2(matchs):.0f} {result.obj:0.3f}")
    print("obj:", result.obj)
    start = time.time()
    best_obj, best_matchs, best_available_match_point = result.LNS()
    end = time.time()

    print(f"걸린 시간: {end - start:.4f}초")
    print("count crossing (via2-via3) after lns:", result.cal_obj1_1(best_matchs))
    print("count crossing (via3-pkg) after lns:", result.cal_obj1_2(best_matchs))
    print("count direction conflict (via2-via3) after lns:", result.cal_obj2_1(best_matchs))
    print("count direction conflict (via3-pkg) after lns:", result.cal_obj2_2(best_matchs))
    print("sum distance (via2-via3) after lns:", result.cal_obj4_1(best_matchs))
    print("sum distance (via3-pkg) after lns:", result.cal_obj4_2(best_matchs))
    print("obj after lns:", result.cal_obj(best_matchs))
    print(f"{result.cal_obj1_1(best_matchs):.0f}/{result.cal_obj1_2(best_matchs):.0f}/{result.cal_obj2_1(best_matchs):.0f}/{result.cal_obj2_2(best_matchs):.0f}/{result.cal_obj4_1(best_matchs):.0f}/{result.cal_obj4_2(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

    for match in best_matchs:
        result_data.loc[match.st, 'via3_x'] = match.mid_coor[0]
        result_data.loc[match.st, 'via3_y'] = match.mid_coor[1]

    result_data.to_csv(f"{OUTPUT_DIR}/new_result_data_s5_ver{parameter.version}.csv", index=False)
    #result_data = pd.read_csv(f"{OUTPUT_DIR}/new_result_data_s5_ver{parameter.version}.csv")

    END = time.time()
    print(f"걸린 시간: {END - START:.4f}초")

    with open(f'{OUTPUT_DIR}/timing_placement_{parameter.version}.json', 'w') as f:
        json.dump({'placement_seconds': END - START}, f)