from setting import *
from functions_sub import *
from functions_improve_with_failed import *

def routing_layer_partial(result_data, N, M, x_min, y_min, masking_nodes, signals, PR_upper_layer, layer):
    # [revision 11/10] 같은 묶음(PR_upper_layer)의 다른 신호들이 지금 가진 경로도 장애물로 막는다.
    #   기존에는 묶음 안 신호의 경로를 모두 빼고 마스크를 만들었기 때문에, 재라우팅에 실패해 옛 경로가 남은
    #   신호와 새로 라우팅된 신호가 겹치거나 교차할 수 있었다(Case 4 seed 4: Sig192-Sig235, Sig223-Sig279).
    n_pr, rows, cols = masking_nodes.shape
    r_L = math.ceil(L_L)
    for j, sig_j in enumerate(PR_upper_layer):
        route_j = sig_j.layer_routes[layer-1]
        if len(route_j) <= 1:
            continue
        others = [k for k in range(n_pr) if k != j]
        if not others:
            continue
        for x, y in route_j:
            x_idx = int((x - x_min) // UNIT)
            y_idx = int((y - y_min) // UNIT)
            if not (0 <= x_idx < rows and 0 <= y_idx < cols):
                continue
            x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, x_idx, y_idx, r_L)
            sub = L_L_circle_template[tx1:tx2, ty1:ty2]
            for k in others:
                masking_nodes[k, x1:x2, y1:y2][sub] = -1

    failed_signals = []
    for i, sig in enumerate(PR_upper_layer):
        sx, sy = sig.via_coords[layer-1]
        ex, ey = sig.via_coords[layer]
        route = single_routing(N, M, x_min, y_min, sx, sy, ex, ey, masking_nodes, i, sig, layer)
        if is_empty_seq(route):  # [revision]
            failed_signals.append(sig)
        else:
            sig.layer_routes[layer-1] = route

    return result_data, signals, failed_signals

def get_start_end(row, x_min, y_min, layer_num):
    if layer_num == 1:
        sx, sy = (int(row['tsv_x'])- x_min) // UNIT, (int(row['tsv_y'])- y_min) // UNIT # 출발 지점
        ex, ey = (int(row['via1_x'])- x_min) // UNIT, (int(row['via1_y'])- y_min) // UNIT # 도착 지점
    elif layer_num == 2:
        sx, sy = (int(row['via1_x'])- x_min) // UNIT, (int(row['via1_y'])- y_min) // UNIT 
        ex, ey = (int(row['via2_x'])- x_min) // UNIT, (int(row['via2_y'])- y_min) // UNIT 
    elif layer_num == 3:
        sx, sy = (int(row['via2_x'])- x_min) // UNIT, (int(row['via2_y'])- y_min) // UNIT 
        ex, ey = (int(row['via3_x'])- x_min) // UNIT, (int(row['via3_y'])- y_min) // UNIT 
    elif layer_num == 4:
        sx, sy = (int(row['via3_x'])- x_min) // UNIT, (int(row['via3_y'])- y_min) // UNIT 
        ex, ey = (int(row['bump_x_post'])- x_min) // UNIT, (int(row['bump_y_post'])- y_min) // UNIT 
    return sx, sy, ex, ey

@njit
def reconstruct_and_mask(end_idx, n, i, M, x_min, y_min, UNIT, previous, rows, cols, r, subset_masking_nodes, circle_template):
    path = []
    cur = end_idx

    mask_indices = []
    for idx in range(n):
        if idx != i:
            mask_indices.append(idx)
    
    while cur != -1:
        cx = cur // M
        cy = cur % M

        path.append([cx * UNIT + x_min, cy * UNIT + y_min])

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, cx, cy, r)
        sub_template = circle_template[tx1:tx2, ty1:ty2]

        h, w = x2 - x1, y2 - y1
        for layer_idx in mask_indices:
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        subset_masking_nodes[layer_idx, x1 + r_idx, y1 + c_idx] = -1
        
        cur = previous[cur]
    
    return path

@njit
def reconstruct_and_mask_for_LAG(end_idx, n, i, M, previous, rows, cols, r, subset_masking_nodes, circle_template):
    path = []
    cur = end_idx

    mask_indices = []
    for idx in range(n):
        if idx != i:
            mask_indices.append(idx)
    
    while cur != -1:
        cx = cur // M
        cy = cur % M

        path.append(cur)

        x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, cx, cy, r)
        sub_template = circle_template[tx1:tx2, ty1:ty2]

        h, w = x2 - x1, y2 - y1
        for layer_idx in mask_indices:
            for r_idx in range(h):
                for c_idx in range(w):
                    if sub_template[r_idx, c_idx]:
                        subset_masking_nodes[layer_idx, x1 + r_idx, y1 + c_idx] = -1
        
        cur = previous[cur]
    
    return path

def routing_layer(result_data, N, M, x_min, y_min, masking_nodes, signals, layer):
    if layer == 1:
        layer_detour_length, layer_detour_ratio = LAYER_DETOUR_LENGTH_1, LAYER_DETOUR_RATIO_1
    elif layer == 2:
        layer_detour_length, layer_detour_ratio = LAYER_DETOUR_LENGTH_2, LAYER_DETOUR_RATIO_2
    elif layer == 3:
        layer_detour_length, layer_detour_ratio = LAYER_DETOUR_LENGTH_3, LAYER_DETOUR_RATIO_3
    elif layer == 4:
        layer_detour_length, layer_detour_ratio = LAYER_DETOUR_LENGTH_4, LAYER_DETOUR_RATIO_4

    n = N * M
    G = np.full(n, INF, dtype=np.float64)
    previous = np.full(n, -1, dtype=np.int64)

    r = math.ceil(L_L)
    circle_template = L_L_circle_template

    master_seed = SEED  # [revision] 실행마다 바뀌는 시드
    rng = np.random.RandomState(master_seed)

    n, rows, cols = masking_nodes.shape
    total = len(result_data)
    prog = 0
    find_route = 0
    base_list = result_data.index.tolist()

    for subgroup in sorted(result_data['subgroup'].unique()):
        best_subset_find_route = 0
        priority_list = []
        for iter in range(min(ITER2, math.factorial(len(result_data[result_data['subgroup'] == subgroup])))):
            subset = result_data[result_data['subgroup'] == subgroup].sample(frac=1, random_state=rng.randint(0, 1_000_000))
            subset = pd.concat([subset.loc[priority_list], subset.drop(priority_list)])
            priority_list = [] # 초기화
            subset_find_route = 0
            subset_path = dict()
            subset_masking_nodes = masking_nodes.copy()
            for idx, row in subset.iterrows():
                i = base_list.index(idx)
                masking_nodes_for_i = subset_masking_nodes[i]

                sx, sy, ex, ey = get_start_end(row, x_min, y_min, layer)
                # start, end 지점이 마스킹되어 있는 경우 해제  
                # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
                subset_masking_nodes[i, sx, sy], subset_masking_nodes[i, ex, ey] = 0, 0

                start_idx = sx * M + sy
                end_idx = ex * M + ey
                start_dx, start_dy = 0, 0

                G.fill(INF)
                previous.fill(-1)

                h = heuristic(sx, sy, ex, ey)
                f = H_COST * h
                G[start_idx] = 0
                queue = [(f, 0, start_idx, sx, sy, start_dx, start_dy)] # f, g, t, start_idx, start_x, start_y, start_dx, start_dy
                slack_dist = signals[idx].cri_dist1 - np.sum(signals[idx].dist) # 현재 레이어의 여유 길이 = 전체 사용 가능 길이 - Placement 길이
                cri_dist = max(h+layer_detour_length, h+slack_dist*layer_detour_ratio)
                #cri_dist = max(h+layer_detour, signals[idx].cri_dist1 - (np.sum(signals[idx].dist) - signals[idx].dist[layer-1]))

                while queue:
                    f, current_dist, u, ux, uy, p_dx, p_dy = heappop(queue)
                    if current_dist > G[u]:
                        continue
                    if u == end_idx:
                        break
                    
                    directions_dist = AFTER[(p_dx, p_dy)]
                    
                    push_list = move(directions_dist, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_nodes_for_i, current_dist, cri_dist, G, previous)
                    for p in push_list:
                        heappush(queue, p)

                # 경로 복원 및 마스킹
                path = reconstruct_and_mask(end_idx, n, i, M, x_min, y_min, UNIT, previous, rows, cols, r, subset_masking_nodes, circle_template)
                path.reverse()
                    
                if u == end_idx:
                    subset_find_route += 1
                else:
                    priority_list.append(idx)
                    path = []
                subset_path[idx] = path

            if subset_find_route >= best_subset_find_route:
                best_subset_find_route = subset_find_route
                best_path = subset_path
                best_masking_nodes = subset_masking_nodes
                if best_subset_find_route == len(subset):
                    break

        for idx, path in best_path.items():
            signals[idx].layer_routes[layer-1] = path
        find_route += best_subset_find_route
        masking_nodes = best_masking_nodes
        prog += len(subset)
        #print(f"[{prog}/{total}] {prog/total:.1%}  경로 탐색 중...")
        #print("======================")
    
    print(f"경로 탐색 성공 [{find_route}/{total}] {find_route/total:.1%}")
    return result_data, signals

def single_routing(N, M, x_min, y_min, sx, sy, ex, ey, masking_nodes, i, sig, layer):
    n = N * M
    G = np.full(n, INF, dtype=np.float64)
    previous = np.full(n, -1, dtype=np.int64)

    masking_nodes_for_i = masking_nodes[i]

    r = math.ceil(L_L)
    circle_template = L_L_circle_template

    n, rows, cols = masking_nodes.shape

    sx, sy = (int(sx - x_min)) // UNIT, (int(sy - y_min)) // UNIT
    ex, ey = (int(ex - x_min)) // UNIT, (int(ey - y_min)) // UNIT

    start_idx = sx * M + sy
    end_idx = ex * M + ey
    start_dx, start_dy = 0, 0

    h = heuristic(sx, sy, ex, ey)
    f = H_COST * h
    G[start_idx] = 0
    queue = [(f, 0, start_idx, sx, sy, start_dx, start_dy)] # f, g, t, start_idx, start_x, start_y, start_dx, start_dy

    slack_dist = sig.cri_dist1 - np.sum(sig.dist) + sig.dist[layer-1] - h ## 수정
    cri_dist = max(h+1, h+slack_dist*1) ## 수정
    #cri_dist = h + DETOUR

    # start, end 지점이 마스킹되어 있는 경우 해제  
    # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, sx, sy, math.ceil(V_L))
    target_area = masking_nodes_for_i[x1:x2, y1:y2]
    target_area[V_L_circle_template[tx1:tx2, ty1:ty2]] = 0
    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, ex, ey, math.ceil(V_L))
    target_area = masking_nodes_for_i[x1:x2, y1:y2]
    target_area[V_L_circle_template[tx1:tx2, ty1:ty2]] = 0

    while queue:
        f, current_dist, u, ux, uy, p_dx, p_dy = heappop(queue)
        #print(heuristic(ux, uy, ex, ey))
        if current_dist > G[u]:
            continue
        if u == end_idx:
            break
                    
        directions_dist = AFTER[(p_dx, p_dy)]
                    
        push_list = move(directions_dist, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_nodes_for_i, current_dist, cri_dist, G, previous)
        for p in push_list:
            heappush(queue, p)

    path = reconstruct_and_mask(end_idx, n, i, M, x_min, y_min, UNIT, previous, rows, cols, r, masking_nodes, circle_template)
    path.reverse()

    if u == end_idx:
        return np.array(path, dtype=np.float64)
    else:
        return []

def partial_routing(result_data, N, M, x_min, y_min, signals, layer, last="n"):
    PR_upper_layer = []
    failed_signals = []
    for i, sig in signals.items():
        if len(sig.layer_routes[layer-1]) >= 1: # routing에 성공한 signal
            continue

        ## 1. end -> start (upper layer 활용)
        if layer == 1 or last == "y": # upper layer 없음
            path1 = -1
        else:
            if layer == 2:
                masking_node = layer2_masking_single(signals, i, N, M, x_min, y_min)
            elif layer == 3:
                masking_node = layer3_masking_single(signals, i, N, M, x_min, y_min)
            elif layer == 4:
                masking_node = layer4_masking_single(signals, i, N, M, x_min, y_min)
            masking_node_via = masking_node_for_via(signals, i, N, M, x_min, y_min, layer-1, layer)

            sx, sy = int(sig.via_coords[layer][0] - x_min) // UNIT, int(sig.via_coords[layer][1] - y_min) // UNIT
            ex, ey = int(sig.via_coords[layer-1][0] - x_min) // UNIT, int(sig.via_coords[layer-1][1] - y_min) // UNIT
            upper_ex, upper_ey = int(sig.via_coords[layer-2][0] - x_min) // UNIT, int(sig.via_coords[layer-2][1] - y_min) // UNIT

            # start, end 지점이 마스킹되어 있는 경우 해제  
            # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
            masking_node[sx, sy], masking_node[ex, ey] = 0, 0

            G = np.full(N * M, INF, dtype=np.float64)
            previous = np.full(N * M, -1, dtype=np.int64)

            start_idx = sx * M + sy
            end_idx = ex * M + ey
            start_dx, start_dy = 0, 0

            h = heuristic(sx, sy, ex, ey)
            f = H_COST * h
            G[start_idx] = 0
            queue = [(f, 0, 0, h, start_idx, sx, sy, start_dx, start_dy)] # f, g, d, t, start_idx, start_x, start_y, start_dx, start_dy

            #slack_dist = sig.cri_dist1 - np.sum(sig.dist) # 현재 레이어의 여유 길이 = 전체 사용 가능 길이 - Placement 길이
            cri_dist = h + DETOUR*5 #max(h+layer_detour_length, h+slack_dist*layer_detour_ratio)
            cri_dist_max = sig.cri_dist1 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer-2])
            cri_dist_min = sig.cri_dist2 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer-2])
            #cri_dist = max(h+layer_detour, sig.cri_dist1 - (np.sum(sig.dist) - sig.dist[layer-1]))
            #print(cri_dist_max, cri_dist_min, heuristic(sx, sy, ex, ey) + heuristic(ex, ey, upper_ex, upper_ey))
            #print(sig.cri_dist1, sig.cri_dist2)
            #print(sig.dist)

            min_h1, min_u1 = INF, -1
            while queue:
                f, g, d, h, u, ux, uy, p_dx, p_dy = heappop(queue)

                if h < min_h1: # target과의 거리가 가장 짧은지?
                    if masking_node_via[ux, uy] == 0: # 해당 위치에 via를 놓을 수 있는지?
                        new_dist = d + heuristic(ux, uy, upper_ex, upper_ey) 
                        #print(new_dist)
                        if new_dist >= cri_dist_min and new_dist <= cri_dist_max:
                            min_h1, min_u1 = h, u
                        #if d + heuristic(ux, uy, ex, ey) <= cri_dist:
                        #    min_h1, min_u1 = h, u

                if g > G[u]:
                    continue
                if u == end_idx:
                    break
                                
                directions_dist = AFTER[(p_dx, p_dy)]
                
                push_list = move_far(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, cri_dist, G, previous)
                for p in push_list:
                    heappush(queue, p)

            # 경로 복원 및 마스킹
            path1 = []
            cur = min_u1
            while cur != -1:
                cx, cy = divmod(cur, M)
                path1.append([cx * UNIT + x_min, cy * UNIT + y_min])  # 좌표로 변환
                cur = previous[cur]

        ## 2. start -> end (below layer 활용)
        if layer == 4: # below layer 없음
            path2 = -1
        else:
            if layer == 1:
                masking_node = layer1_masking_single(signals, i, N, M, x_min, y_min)
            elif layer == 2:
                masking_node = layer2_masking_single(signals, i, N, M, x_min, y_min)
            elif layer == 3:
                masking_node = layer3_masking_single(signals, i, N, M, x_min, y_min)
            masking_node_via = masking_node_for_via(signals, i, N, M, x_min, y_min, layer, layer+1)

            sx, sy = int(sig.via_coords[layer-1][0] - x_min) // UNIT, int(sig.via_coords[layer-1][1] - y_min) // UNIT
            ex, ey = int(sig.via_coords[layer][0] - x_min) // UNIT, int(sig.via_coords[layer][1] - y_min) // UNIT
            below_ex, below_ey = int(sig.via_coords[layer+1][0] - x_min) // UNIT, int(sig.via_coords[layer+1][1] - y_min) // UNIT

            # start, end 지점이 마스킹되어 있는 경우 해제  
            # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
            masking_node[sx, sy], masking_node[ex, ey] = 0, 0

            G = np.full(N * M, INF, dtype=np.float64)
            previous = np.full(N * M, -1, dtype=np.int64)

            start_idx = sx * M + sy
            end_idx = ex * M + ey
            start_dx, start_dy = 0, 0

            h = heuristic(sx, sy, ex, ey)
            f = H_COST * h
            G[start_idx] = 0
            queue = [(f, 0, 0, h, start_idx, sx, sy, start_dx, start_dy)] # f, g, d, t, start_idx, start_x, start_y, start_dx, start_dy

            #slack_dist = sig.cri_dist1 - np.sum(sig.dist) # 현재 레이어의 여유 길이 = 전체 사용 가능 길이 - Placement 길이
            cri_dist = h + DETOUR*5 #max(h+layer_detour_length, h+slack_dist*layer_detour_ratio)
            cri_dist_max = sig.cri_dist1 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer])
            cri_dist_min = sig.cri_dist2 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer])
            #cri_dist = max(h+layer_detour, sig.cri_dist1 - (np.sum(sig.dist) - sig.dist[layer-1]))
            #print(cri_dist_max, cri_dist_min, heuristic(sx, sy, ex, ey) + heuristic(ex, ey, below_ex, below_ey))
            #print(sig.cri_dist1, sig.cri_dist2)
            #print(sig.dist)

            min_h2, min_u2 = INF, -1
            while queue:
                f, g, d, h, u, ux, uy, p_dx, p_dy = heappop(queue)

                if h < min_h2: # target과의 거리가 가장 짧은지?
                    if masking_node_via[ux, uy] == 0: # 해당 위치에 via를 놓을 수 있는지?
                        new_dist = d + heuristic(ux, uy, below_ex, below_ey) 
                        #print(new_dist)
                        if new_dist >= cri_dist_min and new_dist <= cri_dist_max:
                            min_h2, min_u2 = h, u
                        #if d + heuristic(ux, uy, ex, ey) <= cri_dist:
                        #    min_h2, min_u2 = h, u

                if g > G[u]:
                    continue
                if u == end_idx:
                    break
                                
                directions_dist = AFTER[(p_dx, p_dy)]
                
                push_list = move_far(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, cri_dist, G, previous)
                for p in push_list:
                    heappush(queue, p)

            # 경로 복원 및 마스킹
            path2 = []
            cur = min_u2
            while cur != -1:
                cx, cy = divmod(cur, M)
                path2.append([cx * UNIT + x_min, cy * UNIT + y_min])  # 좌표로 변환
                cur = previous[cur]
            path2.reverse()

        """if path1 != -1 and len(path1) >= 1: #upper layer 사용
            sig.layer_routes[layer-1] = np.array(path1, dtype=np.float64)
            sig.via_coords[layer-1] = path1[0]
            if layer == 2:
                result_data.at[i, 'via1_x'] = path1[0][0]
                result_data.at[i, 'via1_y'] = path1[0][1]
            elif layer == 3:
                result_data.at[i, 'via2_x'] = path1[0][0]
                result_data.at[i, 'via2_y'] = path1[0][1]
            elif layer == 4:
                result_data.at[i, 'via3_x'] = path1[0][0]
                result_data.at[i, 'via3_y'] = path1[0][1]
            PR_upper_layer.append(sig)
        else: # below layer 사용
            if path2 == -1 or len(path2) < 1:
                failed_signals.append(sig)
                continue
            sig.layer_routes[layer-1] = np.array(path2, dtype=np.float64)
            sig.via_coords[layer] = path2[-1]
            if layer == 1:
                result_data.at[i, 'via1_x'] = path2[-1][0]
                result_data.at[i, 'via1_y'] = path2[-1][1]
            elif layer == 2:
                result_data.at[i, 'via2_x'] = path2[-1][0]
                result_data.at[i, 'via2_y'] = path2[-1][1]
            elif layer == 3:
                result_data.at[i, 'via3_x'] = path2[-1][0]
                result_data.at[i, 'via3_y'] = path2[-1][1]"""
        if path1 == -1 or (path2 != -1 and len(path1) <= len(path2)): # below layer 사용
            if len(path2) < 1:
                failed_signals.append(sig)
                continue
            sig.layer_routes[layer-1] = np.array(path2, dtype=np.float64)
            sig.via_coords[layer] = path2[-1]
            if layer == 1:
                result_data.at[i, 'via1_x'] = path2[-1][0]
                result_data.at[i, 'via1_y'] = path2[-1][1]
            elif layer == 2:
                result_data.at[i, 'via2_x'] = path2[-1][0]
                result_data.at[i, 'via2_y'] = path2[-1][1]
            elif layer == 3:
                result_data.at[i, 'via3_x'] = path2[-1][0]
                result_data.at[i, 'via3_y'] = path2[-1][1]
        else: # upper layer 사용
            if len(path1) < 1:
                failed_signals.append(sig)
                continue
            sig.layer_routes[layer-1] = np.array(path1, dtype=np.float64)
            sig.via_coords[layer-1] = path1[0]
            if layer == 2:
                result_data.at[i, 'via1_x'] = path1[0][0]
                result_data.at[i, 'via1_y'] = path1[0][1]
            elif layer == 3:
                result_data.at[i, 'via2_x'] = path1[0][0]
                result_data.at[i, 'via2_y'] = path1[0][1]
            elif layer == 4:
                result_data.at[i, 'via3_x'] = path1[0][0]
                result_data.at[i, 'via3_y'] = path1[0][1]
            PR_upper_layer.append(sig)
    
    return result_data, signals, PR_upper_layer, failed_signals

# failed_signals1은 upper layer & below layer 활용이 모두 불가능했던 signal이고, failed_signals2는 upper layer 활용이 불가능했던 signal
# [revision] 이전 층 경로의 끝점. 앞 층 partial 루프가 미연결로 끝나 경로가 비어 있으면 계획된 via 좌표를 사용
def route_end(sig, k):
    r = sig.layer_routes[k]
    if len(r) == 0:
        return list(sig.via_coords[k+1])
    return r[-1]

def partial_routing_with_failed(result_data, N, M, x_min, y_min, signals, failed_signals1, failed_signals2, layer):
    for i, sig in signals.items():
        if sig not in failed_signals2:
            continue
        
        ## start -> end (below layer 활용)
        if layer == 2:
            masking_node = layer2_masking_single(signals, i, N, M, x_min, y_min)
        elif layer == 3:
            masking_node = layer3_masking_single(signals, i, N, M, x_min, y_min)
        masking_node_via = masking_node_for_via(signals, i, N, M, x_min, y_min, layer, layer+1)

        sx, sy = int(route_end(sig, layer-2)[0] - x_min) // UNIT, int(route_end(sig, layer-2)[1] - y_min) // UNIT  # [revision]
        ex, ey = int(sig.via_coords[layer][0] - x_min) // UNIT, int(sig.via_coords[layer][1] - y_min) // UNIT
        below_ex, below_ey = int(sig.via_coords[layer+1][0] - x_min) // UNIT, int(sig.via_coords[layer+1][1] - y_min) // UNIT

        # start, end 지점이 마스킹되어 있는 경우 해제  
        # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
        masking_node[sx, sy], masking_node[ex, ey] = 0, 0

        G = np.full(N * M, INF, dtype=np.float64)
        previous = np.full(N * M, -1, dtype=np.int64)

        start_idx = sx * M + sy
        end_idx = ex * M + ey
        start_dx, start_dy = 0, 0

        h = heuristic(sx, sy, ex, ey)
        f = H_COST * h
        G[start_idx] = 0
        queue = [(f, 0, 0, h, start_idx, sx, sy, start_dx, start_dy)] # f, g, d, t, start_idx, start_x, start_y, start_dx, start_dy

        cri_dist = h + DETOUR*5 #max(h+layer_detour_length, h+slack_dist*layer_detour_ratio)
        cri_dist_max = sig.cri_dist1 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer])
        cri_dist_min = sig.cri_dist2 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer])

        min_h, min_u = INF, -1 #start_idx
        while queue:
            f, g, d, h, u, ux, uy, p_dx, p_dy = heappop(queue)

            if h < min_h: # target과의 거리가 가장 짧은지?
                if masking_node_via[ux, uy] == 0: # 해당 위치에 via를 놓을 수 있는지?
                    new_dist = d + heuristic(ux, uy, below_ex, below_ey) 
                    if new_dist >= cri_dist_min and new_dist <= cri_dist_max:
                        min_h, min_u = h, u       

            if g > G[u]:
                continue
            if u == end_idx:
                break
                                
            directions_dist = AFTER[(p_dx, p_dy)]
                
            push_list = move_far(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, cri_dist, G, previous)
            for p in push_list:
                heappush(queue, p)

        # 경로 복원 및 마스킹
        if min_u == -1:
            failed_signals1.append(sig)

            # 원상 복구
            sig.via_coords[layer-1] = [sx * UNIT + x_min, sy * UNIT + y_min]
            sig.via_coords[layer] = [ex * UNIT + x_min, ey * UNIT + y_min]
            sx_, sy_ = sig.via_coords[layer]
            ex_, ey_ = sig.via_coords[layer+1]
            sig.dist[layer] = (heuristic(sx_, sy_, ex_, ey_))/UNIT
            if layer == 2:
                result_data.at[i, 'via1_x'] = sx * UNIT + x_min
                result_data.at[i, 'via1_y'] = sy * UNIT + y_min

                result_data.at[i, 'via2_x'] = ex * UNIT + x_min
                result_data.at[i, 'via2_y'] = ey * UNIT + y_min
            elif layer == 3:
                result_data.at[i, 'via2_x'] = sx * UNIT + x_min
                result_data.at[i, 'via2_y'] = sy * UNIT + y_min

                result_data.at[i, 'via3_x'] = ex * UNIT + x_min
                result_data.at[i, 'via3_y'] = ey * UNIT + y_min
            continue

        path = []
        cur = min_u
        while cur != -1:
            cx, cy = divmod(cur, M)
            path.append([cx * UNIT + x_min, cy * UNIT + y_min])  # 좌표로 변환
            cur = previous[cur]
        path.reverse()

        sig.layer_routes[layer-1] = np.array(path, dtype=np.float64)
        sig.via_coords[layer] = path[-1]
        sig.via_coords[layer-1] = path[0]
        sx_, sy_ = sig.via_coords[layer]
        ex_, ey_ = sig.via_coords[layer+1]
        sig.dist[layer] = (heuristic(sx_, sy_, ex_, ey_))/UNIT
        if layer == 2:
            result_data.at[i, 'via1_x'] = path[0][0]
            result_data.at[i, 'via1_y'] = path[0][1]

            result_data.at[i, 'via2_x'] = path[-1][0]
            result_data.at[i, 'via2_y'] = path[-1][1]
        elif layer == 3:
            result_data.at[i, 'via2_x'] = path[0][0]
            result_data.at[i, 'via2_y'] = path[0][1]

            result_data.at[i, 'via3_x'] = path[-1][0]
            result_data.at[i, 'via3_y'] = path[-1][1]

    _pr_stall, _pr_best = 0, None  # [revision] L1~L3 partial 루프도 개선 없는 반복 PR_MAX_STALL 회면 종료 (무한 루프 방지)
    _pr_t0 = time.time()  # [revision] PR_TIME_LIMIT 초를 넘기면 종료
    while len(failed_signals1) != 0 and _pr_stall < PR_MAX_STALL:
        if time.time() - _pr_t0 >= PR_TIME_LIMIT:
            print(f"[revision] partial routing(layer {layer}) 종료: 시간 제한 {PR_TIME_LIMIT}초 초과, 미연결 {len(failed_signals1)}개")
            break
        for sig in failed_signals1:
            sig.layer_routes[layer-1] = []
            
        im = improve_with_failed(result_data, N, M, x_min, y_min, signals, failed_signals1, layer)
        print("count routing:", im.obj1)
        print("detour:", im.obj2)
        print("obj:", im.obj)
        start = time.time()
        im.LNS()
        end = time.time()
        print(f"걸린 시간: {end - start:.4f}초")
        print("count routing after lns:", im.cal_obj1())
        print("detour after lns:", im.cal_obj2())
        print("obj after lns:", im.obj)
        signals = im.signals

        new_failed_signals1 = []
        for sig in signals.values():
            if len(sig.layer_routes[layer-1]) < 1:
                new_failed_signals1.append(sig)
        print("###new_failed_signals1:", len(new_failed_signals1))
        if _pr_best is None or len(new_failed_signals1) < _pr_best:  # [revision]
            _pr_best, _pr_stall = len(new_failed_signals1), 0
        else:
            _pr_stall += 1
            if _pr_stall >= PR_MAX_STALL:
                print(f"[revision] partial routing(layer {layer}) 종료: {PR_MAX_STALL}회 연속 개선 없음, 미연결 {len(new_failed_signals1)}개")

        failed_signals1 = []
        for sig in new_failed_signals1:
            i = sig.i
            ## start -> end (below layer 활용)
            if layer == 1:
                masking_node = layer1_masking_single(signals, i, N, M, x_min, y_min)
            elif layer == 2:
                masking_node = layer2_masking_single(signals, i, N, M, x_min, y_min)
            elif layer == 3:
                masking_node = layer3_masking_single(signals, i, N, M, x_min, y_min)
            masking_node_via = masking_node_for_via(signals, i, N, M, x_min, y_min, layer, layer+1)

            if layer == 1:
                sx, sy = int(sig.via_coords[layer-1][0] - x_min) // UNIT, int(sig.via_coords[layer-1][1] - y_min) // UNIT
            else:
                sx, sy = int(route_end(sig, layer-2)[0] - x_min) // UNIT, int(route_end(sig, layer-2)[1] - y_min) // UNIT  # [revision]
            ex, ey = int(sig.via_coords[layer][0] - x_min) // UNIT, int(sig.via_coords[layer][1] - y_min) // UNIT
            below_ex, below_ey = int(sig.via_coords[layer+1][0] - x_min) // UNIT, int(sig.via_coords[layer+1][1] - y_min) // UNIT

            # start, end 지점이 마스킹되어 있는 경우 해제  
            # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
            masking_node[sx, sy], masking_node[ex, ey] = 0, 0

            G = np.full(N * M, INF, dtype=np.float64)
            previous = np.full(N * M, -1, dtype=np.int64)

            start_idx = sx * M + sy
            end_idx = ex * M + ey
            start_dx, start_dy = 0, 0

            h = heuristic(sx, sy, ex, ey)
            f = H_COST * h
            G[start_idx] = 0
            queue = [(f, 0, 0, h, start_idx, sx, sy, start_dx, start_dy)] # f, g, d, t, start_idx, start_x, start_y, start_dx, start_dy

            cri_dist = h + DETOUR*5 #max(h+layer_detour_length, h+slack_dist*layer_detour_ratio)
            cri_dist_max = sig.cri_dist1 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer])
            cri_dist_min = sig.cri_dist2 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer])

            min_h, min_u = INF, -1 #start_idx
            while queue:
                f, g, d, h, u, ux, uy, p_dx, p_dy = heappop(queue)

                if h < min_h: # target과의 거리가 가장 짧은지?
                    if masking_node_via[ux, uy] == 0: # 해당 위치에 via를 놓을 수 있는지?
                        new_dist = d + heuristic(ux, uy, below_ex, below_ey) 
                        if new_dist >= cri_dist_min and new_dist <= cri_dist_max:
                            min_h, min_u = h, u       

                if g > G[u]:
                    continue
                if u == end_idx:
                    break
                                    
                directions_dist = AFTER[(p_dx, p_dy)]
                    
                push_list = move_far(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, cri_dist, G, previous)
                for p in push_list:
                    heappush(queue, p)

            if min_u == -1:
                failed_signals1.append(sig)
                continue
            
            # 경로 복원 및 마스킹
            path = []
            cur = min_u
            while cur != -1:
                cx, cy = divmod(cur, M)
                path.append([cx * UNIT + x_min, cy * UNIT + y_min])  # 좌표로 변환
                cur = previous[cur]
            path.reverse()

            sig.layer_routes[layer-1] = np.array(path, dtype=np.float64)
            sig.via_coords[layer] = path[-1]
            sig.via_coords[layer-1] = path[0]
            sx_, sy_ = sig.via_coords[layer]
            ex_, ey_ = sig.via_coords[layer+1]
            sig.dist[layer] = (heuristic(sx_, sy_, ex_, ey_))/UNIT
            if layer == 2:
                result_data.at[i, 'via1_x'] = path[0][0]
                result_data.at[i, 'via1_y'] = path[0][1]

                result_data.at[i, 'via2_x'] = path[-1][0]
                result_data.at[i, 'via2_y'] = path[-1][1]
            elif layer == 3:
                result_data.at[i, 'via2_x'] = path[0][0]
                result_data.at[i, 'via2_y'] = path[0][1]

                result_data.at[i, 'via3_x'] = path[-1][0]
                result_data.at[i, 'via3_y'] = path[-1][1]

        print("###failed_signals1:", len(failed_signals1))

    # [revision] 종료 시점에 남은 미연결 신호는 이 층 경로를 비워 미연결로 집계
    for sig in failed_signals1:
        sig.layer_routes[layer-1] = []

    return result_data, signals

# [revision] cascade escape: via2 재배치로 L3+L4 예산 확보 후 backward-A*(L4) → L3 재시도
def try_cascade_escape(sig, signals, result_data, N, M, x_min, y_min, layer=4):
    """via2 위치를 바꿔 L3+L4 예산을 늘리고 backward-A*(L4) → L3 routing 을 재시도한다.
    성공 시 sig 를 갱신하고 True, 모두 실패 시 sig 상태를 복구하고 False 를 반환한다."""
    i = sig.i

    # ── 현재 상태 저장 ──────────────────────────────────────────────────────
    orig_via2     = np.array(sig.via_coords[layer-2], dtype=np.float64)
    orig_via3     = np.array(sig.layer_routes[layer-2][-1], dtype=np.float64)
    orig_L2_route = np.array(sig.layer_routes[layer-3], dtype=np.float64)
    orig_L3_route = np.array(sig.layer_routes[layer-2], dtype=np.float64)
    orig_dist_1   = sig.dist[layer-3]
    orig_dist_2   = sig.dist[layer-2]
    orig_dist_3   = sig.dist[layer-1]

    def _restore():
        sig.via_coords[layer-2]   = orig_via2.tolist()
        sig.via_coords[layer-1]   = orig_via3.tolist()
        sig.layer_routes[layer-3] = orig_L2_route
        sig.layer_routes[layer-2] = orig_L3_route
        sig.dist[layer-3]         = orig_dist_1
        sig.dist[layer-2]         = orig_dist_2
        sig.dist[layer-1]         = orig_dist_3

    # ── via2 후보 위치 목록 ─────────────────────────────────────────────────
    masking_node_via2 = masking_node_for_via(signals, i, N, M, x_min, y_min, layer-2, layer-1)
    via1_x, via1_y = sig.via_coords[layer-3]
    via1_gx = int(via1_x - x_min) // UNIT
    via1_gy = int(via1_y - y_min) // UNIT

    cands_ij = np.argwhere(masking_node_via2 == 0)   # (K, 2) grid coords
    if len(cands_ij) == 0:
        return False

    # via1 에서 가까운 순서 (짧은 L2 → 큰 L3+L4 예산)
    dist_to_via1 = np.maximum(np.abs(cands_ij[:, 0] - via1_gx),
                              np.abs(cands_ij[:, 1] - via1_gy))
    cands_ij = cands_ij[np.argsort(dist_to_via1)][:50]

    # L2 마스킹 베이스 (2D) - 호출마다 복사해 사용
    l2_mask_base = layer2_masking_single(signals, i, N, M, x_min, y_min)
    # via3 배치 가능 위치 (backward A* 에서 사용)
    masking_node_via3 = masking_node_for_via(signals, i, N, M, x_min, y_min, layer-1, layer)

    # ── via2 후보별 시도 ────────────────────────────────────────────────────
    for cand_gx, cand_gy in cands_ij:
        cand_x = float(cand_gx * UNIT + x_min)
        cand_y = float(cand_gy * UNIT + y_min)

        # L3·L4 dist 임시 0 → L2 budget 최대화
        sig.dist[layer-2] = 0.0
        sig.dist[layer-1] = 0.0

        # L2 경로 탐색: via1 → cand_via2
        l2_mask = l2_mask_base[np.newaxis, :, :].copy()
        l2_route = single_routing(N, M, x_min, y_min,
                                  via1_x, via1_y, cand_x, cand_y,
                                  l2_mask, 0, sig, layer=2)
        if is_empty_seq(l2_route):
            sig.dist[layer-2] = orig_dist_2
            sig.dist[layer-1] = orig_dist_3
            continue

        d_L2 = 0.0
        px, py = l2_route[0]
        for x, y in l2_route[1:]:
            d_L2 += SQRT2 if (px != x and py != y) else 1.0
            px, py = x, y

        # sig 임시 갱신 (backward A* 에서 cri_dist_max 계산 반영)
        sig.via_coords[layer-2]   = [cand_x, cand_y]
        sig.layer_routes[layer-3] = l2_route
        sig.dist[layer-3]         = d_L2
        sig.dist[layer-2]         = 0.0
        sig.dist[layer-1]         = 0.0

        # ── backward A* (Layer 4): bump → via3 후보 탐색 ────────────────
        masking_node = layer4_masking_single(signals, i, N, M, x_min, y_min)
        bsx_r, bsy_r = sig.via_coords[layer]
        bex_r, bey_r = orig_via3[0], orig_via3[1]
        upper_ex, upper_ey = cand_gx, cand_gy

        bsx_g = int(bsx_r - x_min) // UNIT
        bsy_g = int(bsy_r - y_min) // UNIT
        bex_g = int(bex_r - x_min) // UNIT
        bey_g = int(bey_r - y_min) // UNIT
        masking_node[bsx_g, bsy_g] = 0
        masking_node[bex_g, bey_g] = 0

        G_b    = np.full(N * M, INF, dtype=np.float64)
        prev_b = np.full(N * M, -1, dtype=np.int64)
        sidx_b = bsx_g * M + bsy_g
        eidx_b = bex_g * M + bey_g
        h_b    = heuristic(bsx_g, bsy_g, bex_g, bey_g)
        G_b[sidx_b] = 0
        queue_b = [(H_COST * h_b, 0, 0, h_b, sidx_b, bsx_g, bsy_g, 0, 0)]

        cri_dist_b     = h_b + DETOUR * 5
        cri_dist_max_b = sig.cri_dist1 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer-2])
        cri_dist_min_b = sig.cri_dist2 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer-2])

        min_u_b = []
        while queue_b:
            fb, gb, db, hb, ub, ubx, uby, pdx_b, pdy_b = heappop(queue_b)
            if masking_node_via3[ubx, uby] == 0:
                nd = db + heuristic(ubx, uby, upper_ex, upper_ey)
                if cri_dist_min_b <= nd <= cri_dist_max_b:
                    min_u_b.append((hb, ub))
            if gb > G_b[ub]:
                continue
            if ub == eidx_b:
                break
            dirs_b = AFTER[(pdx_b, pdy_b)]
            for p_b in move_far(dirs_b, gb, db, pdx_b, pdy_b, ub, ubx, uby,
                                 bex_g, bey_g, N, M, masking_node, cri_dist_b, G_b, prev_b):
                heappush(queue_b, p_b)

        if len(min_u_b) == 0:
            # 이 via2 로도 via3 후보 없음 → 복구 후 다음 via2
            sig.via_coords[layer-2]   = orig_via2.tolist()
            sig.layer_routes[layer-3] = orig_L2_route
            sig.dist[layer-3]         = orig_dist_1
            sig.dist[layer-2]         = orig_dist_2
            sig.dist[layer-1]         = orig_dist_3
            continue

        # ── via3 후보 → L3 routing 시도 ──────────────────────────────────
        min_u_b.sort(key=lambda x: x[0])
        min_u_b_ids = [item[1] for item in min_u_b]
        if len(min_u_b_ids) > 100:
            min_u_b_ids = np.random.choice(min_u_b_ids, 100, replace=False).tolist()

        found = False
        for ub in min_u_b_ids:
            path4 = []
            cur = ub
            while cur != -1:
                cx, cy = divmod(cur, M)
                path4.append([cx * UNIT + x_min, cy * UNIT + y_min])
                cur = prev_b[cur]

            sig.layer_routes[layer-1] = np.array(path4, dtype=np.float64)
            sig.via_coords[layer-1]   = path4[0]
            result_data.at[i, 'via3_x'] = path4[0][0]
            result_data.at[i, 'via3_y'] = path4[0][1]

            d_L4 = 0.0
            px, py = path4[0]
            for x, y in path4[1:]:
                d_L4 += SQRT2 if (px != x and py != y) else 1.0
                px, py = x, y
            sig.dist[layer-1] = d_L4
            sig.dist[layer-2] = 0.0  # L3 아직 미결정

            l3_mask = np.zeros((1, N, M), dtype=np.int8)
            l3_mask = layer3_masking_partial(signals, x_min, y_min, l3_mask, [sig])
            l3_sx_r, l3_sy_r = sig.via_coords[layer-2]
            l3_ex_r, l3_ey_r = sig.via_coords[layer-1]
            route3 = single_routing(N, M, x_min, y_min,
                                    l3_sx_r, l3_sy_r, l3_ex_r, l3_ey_r,
                                    l3_mask, 0, sig, layer=3)
            if not is_empty_seq(route3):
                sig.layer_routes[layer-2] = route3
                d_L3 = 0.0
                px, py = route3[0]
                for x, y in route3[1:]:
                    d_L3 += SQRT2 if (px != x and py != y) else 1.0
                    px, py = x, y
                sig.dist[layer-2] = d_L3
                result_data.at[i, 'via2_x'] = cand_x
                result_data.at[i, 'via2_y'] = cand_y
                print(f"[cascade escape] sig {i}: via2 재배치 성공")
                found = True
                break

        if found:
            return True

        # 이 via2 실패 → 복구 후 다음 via2
        sig.via_coords[layer-2]   = orig_via2.tolist()
        sig.layer_routes[layer-3] = orig_L2_route
        sig.dist[layer-3]         = orig_dist_1
        sig.dist[layer-2]         = orig_dist_2
        sig.dist[layer-1]         = orig_dist_3

    # 모든 후보 실패
    _restore()
    return False


# [revision] deep cascade escape: via1 재배치 → L1 단축 → 더 큰 L2+L3+L4 예산 → try_cascade_escape 재시도
def try_cascade_escape_deep(sig, signals, result_data, N, M, x_min, y_min, layer=4):
    """via1 위치를 바꿔 L1을 단축, L2+L3+L4 예산을 늘린 뒤 try_cascade_escape(via2 재배치)를 재시도한다.
    성공 시 sig 갱신 후 True, 모두 실패 시 복구 후 False 반환."""
    i = sig.i

    # 현재 상태 전체 저장
    orig_via1     = np.array(sig.via_coords[layer-3], dtype=np.float64)
    orig_via2     = np.array(sig.via_coords[layer-2], dtype=np.float64)
    orig_via3     = np.array(sig.layer_routes[layer-2][-1], dtype=np.float64)
    orig_L1_route = np.array(sig.layer_routes[layer-4], dtype=np.float64)
    orig_L2_route = np.array(sig.layer_routes[layer-3], dtype=np.float64)
    orig_L3_route = np.array(sig.layer_routes[layer-2], dtype=np.float64)
    orig_dist_0   = sig.dist[layer-4]
    orig_dist_1   = sig.dist[layer-3]
    orig_dist_2   = sig.dist[layer-2]
    orig_dist_3   = sig.dist[layer-1]

    def _restore_all():
        sig.via_coords[layer-3]   = orig_via1.tolist()
        sig.via_coords[layer-2]   = orig_via2.tolist()
        sig.via_coords[layer-1]   = orig_via3.tolist()
        sig.layer_routes[layer-4] = orig_L1_route
        sig.layer_routes[layer-3] = orig_L2_route
        sig.layer_routes[layer-2] = orig_L3_route
        sig.dist[layer-4]         = orig_dist_0
        sig.dist[layer-3]         = orig_dist_1
        sig.dist[layer-2]         = orig_dist_2
        sig.dist[layer-1]         = orig_dist_3

    # via1 후보: via를 놓을 수 있는 위치 중 TSV에 가까운 순 (짧은 L1 → 큰 예산)
    masking_node_via1 = masking_node_for_via(signals, i, N, M, x_min, y_min, layer-3, layer-2)
    tsv_x, tsv_y = sig.via_coords[layer-4]
    tsv_gx = int(tsv_x - x_min) // UNIT
    tsv_gy = int(tsv_y - y_min) // UNIT

    cands_ij = np.argwhere(masking_node_via1 == 0)
    if len(cands_ij) == 0:
        return False

    dist_to_tsv = np.maximum(np.abs(cands_ij[:, 0] - tsv_gx),
                              np.abs(cands_ij[:, 1] - tsv_gy))
    cands_ij = cands_ij[np.argsort(dist_to_tsv)][:20]

    l1_mask_base = layer1_masking_single(signals, i, N, M, x_min, y_min)

    for cand_gx, cand_gy in cands_ij:
        cand_x = float(cand_gx * UNIT + x_min)
        cand_y = float(cand_gy * UNIT + y_min)

        # L2·L3·L4 dist 임시 0 → L1 budget 계산 최대화
        sig.dist[layer-3] = 0.0
        sig.dist[layer-2] = 0.0
        sig.dist[layer-1] = 0.0

        # L1 경로 탐색: TSV → cand_via1
        l1_mask = l1_mask_base[np.newaxis, :, :].copy()
        l1_route = single_routing(N, M, x_min, y_min,
                                  tsv_x, tsv_y, cand_x, cand_y,
                                  l1_mask, 0, sig, layer=1)
        if is_empty_seq(l1_route):
            sig.dist[layer-3] = orig_dist_1
            sig.dist[layer-2] = orig_dist_2
            sig.dist[layer-1] = orig_dist_3
            continue

        d_L1 = 0.0
        px, py = l1_route[0]
        for x, y in l1_route[1:]:
            d_L1 += SQRT2 if (px != x and py != y) else 1.0
            px, py = x, y

        # sig 임시 갱신
        sig.via_coords[layer-3]   = [cand_x, cand_y]
        sig.layer_routes[layer-4] = l1_route
        sig.dist[layer-4]         = d_L1
        sig.dist[layer-3]         = 0.0
        sig.dist[layer-2]         = 0.0
        sig.dist[layer-1]         = 0.0

        # 이 via1로 cascade escape(via2 재배치) 재시도
        if try_cascade_escape(sig, signals, result_data, N, M, x_min, y_min, layer):
            result_data.at[i, 'via1_x'] = cand_x
            result_data.at[i, 'via1_y'] = cand_y
            print(f"[cascade escape deep] sig {i}: via1 재배치 성공")
            return True

        # 실패 → 전체 복구 후 다음 via1 시도
        _restore_all()

    _restore_all()
    return False


# failed_signals1은 upper layer & below layer 활용이 모두 불가능했던 signal이고, failed_signals2는 upper layer 활용이 불가능했던 signal -> 결론적으로 둘다 upper layer 활용이 불가능했음
def partial_routing_with_failed_last_(result_data, N, M, x_min, y_min, signals, failed_signals1, failed_signals2, layer=4):
    for sig in failed_signals2:
        i = sig.i
        # 원상 복구
        sig.via_coords[layer-1] = route_end(sig, layer-2)  # [revision]
        result_data.at[i, 'via3_x'] = route_end(sig, layer-2)[0]
        result_data.at[i, 'via3_y'] = route_end(sig, layer-2)[1]
        
    failed_signals = failed_signals1 + failed_signals2
    first = True
    _pr_stall, _pr_best = 0, None  # [revision] 개선 없는 반복이 PR_MAX_STALL 회 이어지면 종료 (무한 루프 방지)
    _pr_t0 = time.time()  # [revision] PR_TIME_LIMIT 초를 넘기면 종료
    while len(failed_signals) != 0 and _pr_stall < PR_MAX_STALL:
        if time.time() - _pr_t0 >= PR_TIME_LIMIT:
            print(f"[revision] partial routing 종료: 시간 제한 {PR_TIME_LIMIT}초 초과, 미연결 {len(failed_signals)}개")
            break
        for sig in failed_signals:
            sig.layer_routes[layer-1] = []

        if first:
            first = False
        else:
            im = improve_with_failed(result_data, N, M, x_min, y_min, signals, failed_signals, layer)
            print("count routing:", im.obj1)
            print("detour:", im.obj2)
            print("obj:", im.obj)
            start = time.time()
            im.LNS()
            end = time.time()
            print(f"걸린 시간: {end - start:.4f}초")
            print("count routing after lns:", im.cal_obj1())
            print("detour after lns:", im.cal_obj2())
            print("obj after lns:", im.obj)
            signals = im.signals

        new_failed_signals = []
        for sig in signals.values():
            if len(sig.layer_routes[layer-1]) < 1:
                new_failed_signals.append(sig)
        print("###new_failed_signals:", len(new_failed_signals))
        if _pr_best is None or len(new_failed_signals) < _pr_best:  # [revision]
            _pr_best, _pr_stall = len(new_failed_signals), 0
        else:
            _pr_stall += 1
            if _pr_stall >= PR_MAX_STALL:
                print(f"[revision] partial routing 종료: {PR_MAX_STALL}회 연속 개선 없음, 미연결 {len(new_failed_signals)}개")

        failed_signals = []
        failed_signals2 = []
        #PR_upper_layer = []
        for sig in new_failed_signals:
            print(sig.i)
            i = sig.i
            ## end -> start (upper layer 활용)
            masking_node = layer4_masking_single(signals, i, N, M, x_min, y_min)
            masking_node_via = masking_node_for_via(signals, i, N, M, x_min, y_min, layer-1, layer)

            sx, sy = int(sig.via_coords[layer][0] - x_min) // UNIT, int(sig.via_coords[layer][1] - y_min) // UNIT
            ex, ey = int(sig.via_coords[layer-1][0] - x_min) // UNIT, int(sig.via_coords[layer-1][1] - y_min) // UNIT
            upper_ex, upper_ey = int(sig.via_coords[layer-2][0] - x_min) // UNIT, int(sig.via_coords[layer-2][1] - y_min) // UNIT

            # start, end 지점이 마스킹되어 있는 경우 해제  
            # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
            masking_node[sx, sy], masking_node[ex, ey] = 0, 0

            G = np.full(N * M, INF, dtype=np.float64)
            previous = np.full(N * M, -1, dtype=np.int64)

            start_idx = sx * M + sy
            end_idx = ex * M + ey
            start_dx, start_dy = 0, 0

            h = heuristic(sx, sy, ex, ey)
            f = H_COST * h
            G[start_idx] = 0
            queue = [(f, 0, 0, h, start_idx, sx, sy, start_dx, start_dy)] # f, g, d, t, start_idx, start_x, start_y, start_dx, start_dy

            cri_dist = h + DETOUR*5 #max(h+layer_detour_length, h+slack_dist*layer_detour_ratio)
            cri_dist_max = sig.cri_dist1 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer-2])
            cri_dist_min = sig.cri_dist2 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer-2])

            min_u = []
            #min_h, min_u = INF, -1 #start_idx
            while queue:
                f, g, d, h, u, ux, uy, p_dx, p_dy = heappop(queue)

                if masking_node_via[ux, uy] == 0: # 해당 위치에 via를 놓을 수 있는지?
                    new_dist = d + heuristic(ux, uy, upper_ex, upper_ey) 
                    if new_dist >= cri_dist_min and new_dist <= cri_dist_max:
                        min_u.append((h, u))
                """if h < min_h: # target과의 거리가 가장 짧은지?
                    if masking_node_via[ux, uy] == 0: # 해당 위치에 via를 놓을 수 있는지?
                        new_dist = d + heuristic(ux, uy, upper_ex, upper_ey) 
                        if new_dist >= cri_dist_min and new_dist <= cri_dist_max:
                            min_h, min_u = h, u"""       

                if g > G[u]:
                    continue
                if u == end_idx:
                    break
                                    
                directions_dist = AFTER[(p_dx, p_dy)]
                    
                push_list = move_far(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, cri_dist, G, previous)
                for p in push_list:
                    heappush(queue, p)

            if len(min_u) == 0:
            #if min_u == -1:
                failed_signals.append(sig)
                continue
            
            find_route = False
            min_u.sort(key=lambda x: x[0])
            min_u = [item[1] for item in min_u]
            print(len(min_u))
            np.random.seed(42)
            if len(min_u) > 100:
                min_u = np.random.choice(min_u, size=100, replace=False).tolist()
            for u in min_u:
                # 경로 복원 및 마스킹
                path = []
                cur = u #min_u
                while cur != -1:
                    cx, cy = divmod(cur, M)
                    path.append([cx * UNIT + x_min, cy * UNIT + y_min])  # 좌표로 변환
                    cur = previous[cur]

                sig.layer_routes[layer-1] = np.array(path, dtype=np.float64)
                sig.via_coords[layer-1] = path[0]
                result_data.at[i, 'via3_x'] = path[0][0]
                result_data.at[i, 'via3_y'] = path[0][1]
                total_dist = 0
                px, py = path[0]
                for x, y in path[1:]:
                    if px != x and py != y: # 대각 이동
                        total_dist += SQRT2
                    else: # 직진
                        total_dist += 1
                    px, py = x, y
                sig.dist[layer-1] = total_dist

                layer3_masking_nodes = np.zeros((1, N, M), dtype=np.int8)
                layer3_masking_nodes = layer3_masking_partial(signals, x_min, y_min, layer3_masking_nodes, [sig])
                sx, sy = sig.via_coords[layer-2]
                ex, ey = sig.via_coords[layer-1]
                route = single_routing(N, M, x_min, y_min, sx, sy, ex, ey, layer3_masking_nodes, 0, sig, layer=3)
                if not is_empty_seq(route):  # [revision]
                    sig.layer_routes[layer-2] = route
                    find_route = True
                    print("find!")
                    break
            
            if not find_route:
                failed_signals2.append(sig)
                print("not find")
            """PR_upper_layer.append(sig)

        layer3_masking_nodes = np.zeros((len(PR_upper_layer), N, M), dtype=np.int8)
        layer3_masking_nodes = layer3_masking_partial(signals, x_min, y_min, layer3_masking_nodes, PR_upper_layer)
        result_data, signals, failed_signals2 = routing_layer_partial(result_data, N, M, x_min, y_min, layer3_masking_nodes, signals, PR_upper_layer, layer=3)"""

        for sig in failed_signals2:
            i = sig.i
            # 원상 복구 후 LNS 대상에 추가 (cascade escape 미사용)
            sig.via_coords[layer-1] = route_end(sig, layer-2)  # [revision]
            result_data.at[i, 'via3_x'] = route_end(sig, layer-2)[0]
            result_data.at[i, 'via3_y'] = route_end(sig, layer-2)[1]
            failed_signals.append(sig)

        print("###failed_signals:", len(failed_signals))

    # [revision] 종료 시점에 남은 미연결 신호는 L4 경로를 비워 미연결로 집계 (마지막 시도 경로가 남아 연결된 것처럼 보이는 것 방지)
    for sig in failed_signals:
        sig.layer_routes[layer-1] = []

    return result_data, signals

# failed_signals1은 upper layer & below layer 활용이 모두 불가능했던 signal이고, failed_signals2는 upper layer 활용이 불가능했던 signal -> 결론적으로 둘다 upper layer 활용이 불가능했음
def partial_routing_with_failed_last(result_data, N, M, x_min, y_min, signals, failed_signals1, failed_signals2, layer=4):
    for sig in failed_signals2:
        i = sig.i
        # 원상 복구
        sig.via_coords[layer-1] = route_end(sig, layer-2)  # [revision]
        result_data.at[i, 'via3_x'] = route_end(sig, layer-2)[0]
        result_data.at[i, 'via3_y'] = route_end(sig, layer-2)[1]
        
    failed_signals = failed_signals1 + failed_signals2
    _pr_stall, _pr_best = 0, None  # [revision] 개선 없는 반복이 PR_MAX_STALL 회 이어지면 종료 (무한 루프 방지)
    _pr_t0 = time.time()  # [revision] PR_TIME_LIMIT 초를 넘기면 종료
    while len(failed_signals) != 0 and _pr_stall < PR_MAX_STALL:
        if time.time() - _pr_t0 >= PR_TIME_LIMIT:
            print(f"[revision] partial routing 종료: 시간 제한 {PR_TIME_LIMIT}초 초과, 미연결 {len(failed_signals)}개")
            break
        for sig in failed_signals:
            sig.layer_routes[layer-1] = []
            
        im = improve_with_failed(result_data, N, M, x_min, y_min, signals, failed_signals, layer)
        print("count routing:", im.obj1)
        print("detour:", im.obj2)
        print("obj:", im.obj)
        start = time.time()
        im.LNS()
        end = time.time()
        print(f"걸린 시간: {end - start:.4f}초")
        print("count routing after lns:", im.cal_obj1())
        print("detour after lns:", im.cal_obj2())
        print("obj after lns:", im.obj)
        signals = im.signals

        new_failed_signals = []
        for sig in signals.values():
            if len(sig.layer_routes[layer-1]) < 1:
                new_failed_signals.append(sig)
        print("###new_failed_signals:", len(new_failed_signals))
        if _pr_best is None or len(new_failed_signals) < _pr_best:  # [revision]
            _pr_best, _pr_stall = len(new_failed_signals), 0
        else:
            _pr_stall += 1
            if _pr_stall >= PR_MAX_STALL:
                print(f"[revision] partial routing 종료: {PR_MAX_STALL}회 연속 개선 없음, 미연결 {len(new_failed_signals)}개")

        failed_signals = []
        failed_signals2 = []
        #PR_upper_layer = []
        for sig in new_failed_signals:
            print(sig.i)
            i = sig.i
            ## end -> start (upper layer 활용)
            masking_node = layer4_masking_single(signals, i, N, M, x_min, y_min)
            masking_node_via = masking_node_for_via(signals, i, N, M, x_min, y_min, layer-1, layer)

            sx, sy = int(sig.via_coords[layer][0] - x_min) // UNIT, int(sig.via_coords[layer][1] - y_min) // UNIT
            ex, ey = int(sig.via_coords[layer-1][0] - x_min) // UNIT, int(sig.via_coords[layer-1][1] - y_min) // UNIT
            upper_ex, upper_ey = int(sig.via_coords[layer-2][0] - x_min) // UNIT, int(sig.via_coords[layer-2][1] - y_min) // UNIT

            # start, end 지점이 마스킹되어 있는 경우 해제  
            # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
            masking_node[sx, sy], masking_node[ex, ey] = 0, 0

            G = np.full(N * M, INF, dtype=np.float64)
            previous = np.full(N * M, -1, dtype=np.int64)

            start_idx = sx * M + sy
            end_idx = ex * M + ey
            start_dx, start_dy = 0, 0

            h = heuristic(sx, sy, ex, ey)
            f = H_COST * h
            G[start_idx] = 0
            queue = [(f, 0, 0, h, start_idx, sx, sy, start_dx, start_dy)] # f, g, d, t, start_idx, start_x, start_y, start_dx, start_dy

            cri_dist = h + DETOUR*5 #max(h+layer_detour_length, h+slack_dist*layer_detour_ratio)
            cri_dist_max = sig.cri_dist1 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer-2])
            cri_dist_min = sig.cri_dist2 - np.sum(sig.dist) + (sig.dist[layer-1] + sig.dist[layer-2])
            #print(h, sig.dist[layer-2])
            #print(cri_dist_max, cri_dist_min)

            min_u = []
            #min_h, min_u = INF, -1 #start_idx
            while queue:
                f, g, d, h, u, ux, uy, p_dx, p_dy = heappop(queue)

                if masking_node_via[ux, uy] == 0: # 해당 위치에 via를 놓을 수 있는지?
                    new_dist = d + heuristic(ux, uy, upper_ex, upper_ey) 
                    if new_dist >= cri_dist_min and new_dist <= cri_dist_max:
                        min_u.append((h, u))
                """if h < min_h: # target과의 거리가 가장 짧은지?
                    if masking_node_via[ux, uy] == 0: # 해당 위치에 via를 놓을 수 있는지?
                        new_dist = d + heuristic(ux, uy, upper_ex, upper_ey) 
                        if new_dist >= cri_dist_min and new_dist <= cri_dist_max:
                            min_h, min_u = h, u"""       

                if g > G[u]:
                    continue
                if u == end_idx:
                    break
                                    
                directions_dist = AFTER[(p_dx, p_dy)]
                    
                push_list = move_far(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, cri_dist, G, previous)
                for p in push_list:
                    heappush(queue, p)

            if len(min_u) == 0:
            #if min_u == -1:
                failed_signals.append(sig)
                continue
            
            find_route = False
            min_u.sort(key=lambda x: x[0])
            min_u = [item[1] for item in min_u]
            print(len(min_u))
            if len(min_u) > 100:
                min_u = np.random.choice(min_u, size=100, replace=False).tolist()
            for u in min_u:
                # 경로 복원 및 마스킹
                path = []
                cur = u #min_u
                while cur != -1:
                    cx, cy = divmod(cur, M)
                    path.append([cx * UNIT + x_min, cy * UNIT + y_min])  # 좌표로 변환
                    cur = previous[cur]

                sig.layer_routes[layer-1] = np.array(path, dtype=np.float64)
                sig.via_coords[layer-1] = path[0]
                result_data.at[i, 'via3_x'] = path[0][0]
                result_data.at[i, 'via3_y'] = path[0][1]
                total_dist = 0
                px, py = path[0]
                for x, y in path[1:]:
                    if px != x and py != y: # 대각 이동
                        total_dist += SQRT2
                    else: # 직진
                        total_dist += 1
                    px, py = x, y
                sig.dist[layer-1] = total_dist

                layer3_masking_nodes = np.zeros((1, N, M), dtype=np.int8)
                layer3_masking_nodes = layer3_masking_partial(signals, x_min, y_min, layer3_masking_nodes, [sig])
                sx, sy = sig.via_coords[layer-2]
                ex, ey = sig.via_coords[layer-1]
                route = single_routing(N, M, x_min, y_min, sx, sy, ex, ey, layer3_masking_nodes, 0, sig, layer=3)
                if not is_empty_seq(route):  # [revision]
                    sig.layer_routes[layer-2] = route
                    find_route = True
                    print("find!")
                    break
            
            if not find_route:
                failed_signals2.append(sig)
                print("not find")
            """PR_upper_layer.append(sig)

        layer3_masking_nodes = np.zeros((len(PR_upper_layer), N, M), dtype=np.int8)
        layer3_masking_nodes = layer3_masking_partial(signals, x_min, y_min, layer3_masking_nodes, PR_upper_layer)
        result_data, signals, failed_signals2 = routing_layer_partial(result_data, N, M, x_min, y_min, layer3_masking_nodes, signals, PR_upper_layer, layer=3)"""

        for sig in failed_signals2:
            i = sig.i
            # 원상 복구 후 LNS 대상에 추가 (cascade escape 미사용)
            sig.via_coords[layer-1] = route_end(sig, layer-2)  # [revision]
            result_data.at[i, 'via3_x'] = route_end(sig, layer-2)[0]
            result_data.at[i, 'via3_y'] = route_end(sig, layer-2)[1]
            failed_signals.append(sig)

        print("###failed_signals:", len(failed_signals))

    # [revision] 종료 시점에 남은 미연결 신호는 L4 경로를 비워 미연결로 집계 (마지막 시도 경로가 남아 연결된 것처럼 보이는 것 방지)
    for sig in failed_signals:
        sig.layer_routes[layer-1] = []

    return result_data, signals