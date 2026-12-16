import os
from new_function import *
from new_improve_final import *


if __name__ == '__main__':
    START = time.time()
    xp.begin('preprocess (read input)')  # [revision] timer
    parameter_file_dir = './InputFiles/new_parameters.csv'                              # 파라미터 파일
                
    result_file_dir = os.environ.get('HBM_TESTCASE', './InputFiles/testcase1.csv')  # [revision] Case 2~5 = testcase1~4                                      # 배치 결과 파일

    result_data = pd.read_csv(result_file_dir)
    result_data['tsv_y'] = [int(value) for value in round(result_data['tsv_y'], -1)] # BASE BUMP의 Y좌표 수정 (일의 자리에서 반올림)
    origin_data = copy.deepcopy(result_data)
    result_data = result_data[result_data['group'].isin(['group1', 'group2', 'group3', 'group4', 'group5'])].reset_index(drop=True) # 2025년 과제 - Signal만 사용

    parameter = para(result_data, parameter_file_dir)
    
    xp.begin('S3 candidates + initial matching')  # [revision] timer
    ## 3. Base-Via2-PKG 개선
    available_via2_point = []
    for y in range(parameter.nb_via2_y_gridline):
        for x in range(parameter.nb_via2_x_gridline):
            available_via2_point.append(x + y * parameter.nb_via2_x_gridline)

    result_data, group_split_criteria = make_group3(result_data, parameter.BASE_x_unit, parameter.BASE_y_unit)
    dense_signal = find_dense_regions(result_data, parameter.BASE_x_unit, parameter.BASE_y_unit)
                
    OD_base_via2_pkg, OD_base_via2, OD_via2_pkg, via2_x_array, via2_y_array = make_base_via2_pkg_OD(result_data, available_via2_point, parameter.via2_x_gridline, parameter.via2_y_gridline)

    eligibility_via2_dict = make_via2_eligibility_dict_final(result_data, dense_signal, available_via2_point, OD_base_via2_pkg, OD_base_via2, parameter)

    lengths = [len(v) for v in eligibility_via2_dict.values()]

    # Base-Via2 매칭
    all_result = []
    x_list = st_end_selection(available_via2_point, result_data.index.tolist(), eligibility_via2_dict, OD_base_via2_pkg)#OD_base_via2)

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
        base_x, base_y, via2_x, via2_y, pkg_x, pkg_y = row['tsv_x'], row['tsv_y'], row['via2_x'], row['via2_y'], row['bump_x_post'], row['bump_y_post']
        via2_x_idx, via2_y_idx = parameter.via2_x_gridline.index(via2_x), parameter.via2_y_gridline.index(via2_y)
        via2 = via2_x_idx + (via2_y_idx * parameter.nb_via2_x_gridline)
        pkg_x_idx, pkg_y_idx = parameter.x_gridline.index(pkg_x), parameter.y_gridline.index(pkg_y)
        pkg = pkg_x_idx + (pkg_y_idx * parameter.nb_x_gridline)
        match = Match_final(idx, via2, pkg, int(row['group'][-1]), check_partition(base_x, base_y), (base_x, base_y), (via2_x, via2_y), (pkg_x, pkg_y), row['netname'])
        matchs.append(match)

    result = Result_final(matchs, via2_x_array, via2_y_array, available_via2_point, eligibility_via2_dict, parameter.iteration, parameter, step=1)

    """print("count crossing (base-via):", result.cal_obj1_1(matchs))
    print("count crossing (via-pkg):", result.cal_obj1_2(matchs))
    print("count direction conflict (base-via):", result.cal_obj2_1(matchs))
    print("count direction conflict (via-pkg):", result.cal_obj2_2(matchs))
    print("sum distance (base-via):", result.cal_obj4_1(matchs))
    print("sum distance (via-base):", result.cal_obj4_2(matchs))"""
    print(f"{result.cal_obj1_1(matchs):.0f}/{result.cal_obj1_2(matchs):.0f}/{result.cal_obj2_1(matchs):.0f}/{result.cal_obj2_2(matchs):.0f}/{result.cal_obj4_1(matchs):.0f}/{result.cal_obj4_2(matchs):.0f} {result.obj:0.3f}")
    #print("obj:", result.obj)
    xp.begin('S3 LNS')  # [revision] timer
    start = time.time()
    best_obj, best_matchs, best_available_match_point = result.LNS()
    end = time.time()
    xp.begin('S3 write/convert results')  # [revision] timer

    """print(f"걸린 시간: {end - start:.4f}초")
    print("count crossing (base-via) after lns:", result.cal_obj1_1(best_matchs))
    print("count crossing (via-pkg) after lns:", result.cal_obj1_2(best_matchs))
    print("count direction conflict (base-via) after lns:", result.cal_obj2_1(best_matchs))
    print("count direction conflict (via-pkg) after lns:", result.cal_obj2_2(best_matchs))
    print("sum distance (base-via) after lns:", result.cal_obj4_1(best_matchs))
    print("sum distance (via-pkg) after lns:", result.cal_obj4_2(best_matchs))
    print("obj after lns:", result.cal_obj(best_matchs))"""
    print(f"{result.cal_obj1_1(best_matchs):.0f}/{result.cal_obj1_2(best_matchs):.0f}/{result.cal_obj2_1(best_matchs):.0f}/{result.cal_obj2_2(best_matchs):.0f}/{result.cal_obj4_1(best_matchs):.0f}/{result.cal_obj4_2(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

    for match in best_matchs:
        result_data.loc[match.st, 'via2_x'] = match.mid_coor[0]
        result_data.loc[match.st, 'via2_y'] = match.mid_coor[1]

    result_data.to_csv(f"new_result_data_s3_ver{parameter.version}.csv", index=False)
    result_data = pd.read_csv(f"new_result_data_s3_ver{parameter.version}.csv")


    find_out_regions(result_data)
    xp.begin('S4 candidates + initial matching')  # [revision] timer
    ## 4. Base-Via1-Via2 매칭 & 개선
    available_via1_point = make_base_dummy_via2_avoid(result_data, parameter.via1_x_gridline, parameter.via1_y_gridline, parameter.nb_via1_x_gridline, parameter.nb_via1_y_gridline)

    OD_base_via1_via2, OD_base_via1, base_x_array, base_y_array, via1_x_array, via1_y_array = make_via1_OD(result_data, available_via1_point, parameter.via1_x_gridline, parameter.via1_y_gridline)
    eligibility_via1_dict = make_via1_eligibility_dict(result_data, available_via1_point, OD_base_via1_via2, OD_base_via1, parameter)

    # Base-Via1 매칭
    all_result = []
    x_list = st_end_selection(available_via1_point, result_data.index.tolist(), eligibility_via1_dict, OD_base_via1_via2)#OD_base_via1)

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

    """print("count crossing (base-via1):", result.cal_obj1_1(matchs))
    print("count crossing (via1-via2):", result.cal_obj1_2(matchs))
    print("count direction conflict (base-via1):", result.cal_obj2_1(matchs))
    print("count direction conflict (via1-via2):", result.cal_obj2_2(matchs))
    print("sum distance (base-via1):", result.cal_obj4_1(matchs))
    print("sum distance (via1-via2):", result.cal_obj4_2(matchs))"""
    print(f"{result.cal_obj1_1(matchs):.0f}/{result.cal_obj1_2(matchs):.0f}/{result.cal_obj2_1(matchs):.0f}/{result.cal_obj2_2(matchs):.0f}/{result.cal_obj4_1(matchs):.0f}/{result.cal_obj4_2(matchs):.0f} {result.obj:0.3f}")
    #print("obj:", result.obj)
    xp.begin('S4 LNS')  # [revision] timer
    start = time.time()
    best_obj, best_matchs, best_available_match_point = result.LNS()
    end = time.time()
    xp.begin('S4 write/convert results')  # [revision] timer

    """print(f"걸린 시간: {end - start:.4f}초")
    print("count crossing (base-via1) after lns:", result.cal_obj1_1(best_matchs))
    print("count crossing (via1-via2) after lns:", result.cal_obj1_2(best_matchs))
    print("count direction conflict (base-via1) after lns:", result.cal_obj2_1(best_matchs))
    print("count direction conflict (via1-via2) after lns:", result.cal_obj2_2(best_matchs))
    print("sum distance (base-via1) after lns:", result.cal_obj4_1(best_matchs))
    print("sum distance (via1-via2) after lns:", result.cal_obj4_2(best_matchs))
    print("obj after lns:", result.cal_obj(best_matchs))"""
    print(f"{result.cal_obj1_1(best_matchs):.0f}/{result.cal_obj1_2(best_matchs):.0f}/{result.cal_obj2_1(best_matchs):.0f}/{result.cal_obj2_2(best_matchs):.0f}/{result.cal_obj4_1(best_matchs):.0f}/{result.cal_obj4_2(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

    for match in best_matchs:
        result_data.loc[match.st, 'via1_x'] = match.mid_coor[0]
        result_data.loc[match.st, 'via1_y'] = match.mid_coor[1]

    result_data.to_csv(f"new_result_data_s4_ver{parameter.version}.csv", index=False)
    result_data = pd.read_csv(f"new_result_data_s4_ver{parameter.version}.csv")


    xp.begin('S5 candidates + initial matching')  # [revision] timer
    ## 5. Via2-Via3-PKG 매칭 & 개선
    available_via3_point = make_pkg_dummy_via2_avoid(result_data, parameter.via3_x_gridline, parameter.via3_y_gridline, parameter.nb_via3_x_gridline, parameter.nb_via3_y_gridline)

    OD_via2_via3_pkg, OD_via2_via3, via2_x_array, via2_y_array, via3_x_array, via3_y_array = make_via3_OD(result_data, available_via3_point, parameter.via3_x_gridline, parameter.via3_y_gridline)
    eligibility_via3_dict = make_via3_eligibility_dict(result_data, available_via3_point, OD_via2_via3_pkg, OD_via2_via3, parameter)

    # Via2-Via3 매칭
    all_result = []
    x_list = st_end_selection(available_via3_point, result_data.index.tolist(), eligibility_via3_dict, OD_via2_via3_pkg)#OD_via2_via3)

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

    """print("count crossing (via2-via3):", result.cal_obj1_1(matchs))
    print("count crossing (via3-pkg):", result.cal_obj1_2(matchs))
    print("count direction conflict (via2-via3):", result.cal_obj2_1(matchs))
    print("count direction conflict (via3-pkg):", result.cal_obj2_2(matchs))
    print("sum distance (via2-via3):", result.cal_obj4_1(matchs))
    print("sum distance (via3-pkg):", result.cal_obj4_2(matchs))"""
    print(f"{result.cal_obj1_1(matchs):.0f}/{result.cal_obj1_2(matchs):.0f}/{result.cal_obj2_1(matchs):.0f}/{result.cal_obj2_2(matchs):.0f}/{result.cal_obj4_1(matchs):.0f}/{result.cal_obj4_2(matchs):.0f} {result.obj:0.3f}")
    #print("obj:", result.obj)
    xp.begin('S5 LNS')  # [revision] timer
    start = time.time()
    best_obj, best_matchs, best_available_match_point = result.LNS()
    end = time.time()
    xp.begin('S5 write/convert results')  # [revision] timer

    """print(f"걸린 시간: {end - start:.4f}초")
    print("count crossing (via2-via3) after lns:", result.cal_obj1_1(best_matchs))
    print("count crossing (via3-pkg) after lns:", result.cal_obj1_2(best_matchs))
    print("count direction conflict (via2-via3) after lns:", result.cal_obj2_1(best_matchs))
    print("count direction conflict (via3-pkg) after lns:", result.cal_obj2_2(best_matchs))
    print("sum distance (via2-via3) after lns:", result.cal_obj4_1(best_matchs))
    print("sum distance (via3-pkg) after lns:", result.cal_obj4_2(best_matchs))
    print("obj after lns:", result.cal_obj(best_matchs))"""
    print(f"{result.cal_obj1_1(best_matchs):.0f}/{result.cal_obj1_2(best_matchs):.0f}/{result.cal_obj2_1(best_matchs):.0f}/{result.cal_obj2_2(best_matchs):.0f}/{result.cal_obj4_1(best_matchs):.0f}/{result.cal_obj4_2(best_matchs):.0f} {result.cal_obj(best_matchs):0.3f} {end - start:.3f}s")

    for match in best_matchs:
        result_data.loc[match.st, 'via3_x'] = match.mid_coor[0]
        result_data.loc[match.st, 'via3_y'] = match.mid_coor[1]

    result_data.to_csv(f"new_result_data_s5_ver{parameter.version}.csv", index=False)
    #result_data = pd.read_csv(f"new_result_data_s5_ver{parameter.version}.csv")

    END = time.time()
    print(f"걸린 시간: {END - START:.4f}초")