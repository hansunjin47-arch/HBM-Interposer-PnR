from setting import *
from functions import *
from functions_sub import *

class improve_with_failed:
    def __init__(self, pkg_candidate_data, origin_data, result_data, N, M, x_min, y_min, signals, failed_signals, layer, max_iter = 100, ITER_R1 = 10, max_no_improve = 100):
        self.layer = layer
        if layer == 1:
            self.layer_detour_length, self.layer_detour_ratio = LAYER_DETOUR_LENGTH_1, LAYER_DETOUR_RATIO_1
        elif layer == 2:
            self.layer_detour_length, self.layer_detour_ratio = LAYER_DETOUR_LENGTH_2, LAYER_DETOUR_RATIO_2
        elif layer == 3:
            self.layer_detour_length, self.layer_detour_ratio = LAYER_DETOUR_LENGTH_3, LAYER_DETOUR_RATIO_3
        elif layer == 4:
            self.layer_detour_length, self.layer_detour_ratio = LAYER_DETOUR_LENGTH_4, LAYER_DETOUR_RATIO_4
        self.max_iter = max_iter
        self.ITER_R1 = ITER_R1
        self.max_no_improve = max_no_improve
        
        self.pkg_candidate_data = pkg_candidate_data
        self.origin_data = origin_data
        self.result_data = result_data
        self.N = N
        self.M = M
        self.x_min = x_min
        self.y_min = y_min
        self.weight = np.ones(len(signals))
        for sig in signals.values():
            sig.layer_routes[self.layer-1] = np.array(sig.layer_routes[self.layer-1], dtype=np.float64)
            if sig in failed_signals:
                self.weight[sig.i] = 100
        self.signals = signals

        self.optimal = len(signals)
        self.h_arr = self.cal_h_arr()
        self.dist_arr = self.cal_dist_arr()
        self.a1, self.a2 = 1, -1/(len(signals)*100)
        self.obj, self.obj1, self.obj2 = self.cal_obj()

        self.idx_arr = result_data.index.to_numpy()
        self.idx_to_pos = pd.Series(range(len(result_data)), index=result_data.index).to_dict()
        self.G  = np.full(N * M, INF, dtype=np.float64)
        self.previous = np.full(N * M, -1, dtype=np.int64)

    def cal_h_arr(self):
        h_arr = np.full(len(self.signals), INF, dtype=np.float64)
        layer, x_min, y_min = self.layer, self.x_min, self.y_min
        for i, sig in enumerate(self.signals.values()):
            sx, sy = int(sig.via_coords[layer-1][0] - x_min) // UNIT, int(sig.via_coords[layer-1][1] - y_min) // UNIT
            ex, ey = int(sig.via_coords[layer][0] - x_min) // UNIT, int(sig.via_coords[layer][1] - y_min) // UNIT
            h_arr[i] = heuristic(sx, sy, ex, ey)
        return h_arr

    def cal_dist_arr(self):
        dist_arr = np.full(len(self.signals), NO_ROUTING, dtype=np.float64)
        for i, sig in enumerate(self.signals.values()):
            route = sig.layer_routes[self.layer-1]
            if len(route) < 2:
                continue
            total_dist = 0
            px, py = route[0]
            for x, y in route[1:]:
                if px != x and py != y: # 대각 이동
                    total_dist += SQRT2
                else: # 직진
                    total_dist += 1
                px, py = x, y
            dist_arr[i] = total_dist

        return dist_arr
    
    def cal_obj(self):
        return self.a1*self.cal_obj1() + self.a2*self.cal_obj2(), self.cal_obj1(), self.cal_obj2()

    def cal_obj1(self): # routing된 signal 수
        obj1 = 0
        for sig in self.signals.values():
            if len(sig.layer_routes[self.layer-1]) >= 1:
                obj1 += self.weight[sig.i]
        return obj1

    def cal_obj2(self): # detour 정도
        return np.sum(np.maximum(0, self.dist_arr - self.h_arr))

    def LNS(self):
        optimal, best_obj, best_signals, best_dist_arr = self.optimal, self.obj, self.signals, self.dist_arr
        no_improve = 0
        if best_obj >= optimal-1:
            all_routing = True
        else:
            all_routing = False

        for t in range(self.max_iter):
            cur_signals = best_signals.copy()

            if not all_routing:
                r = random.random()
            else:
                r = random.uniform(4/6, 1)
            if r < 1/6:
                destroy_indices = self.destroy1(cur_signals)
            elif r < 2/6:
                destroy_indices = self.destroy2(cur_signals)
            elif r < 3/6:
                destroy_indices = self.destroy3(cur_signals)
            elif r < 4/6:
                destroy_indices = self.destroy4(cur_signals)
            elif r < 5/6:
                destroy_indices = self.destroy5(cur_signals, best_dist_arr)
            else:
                destroy_indices = self.destroy6(cur_signals, best_dist_arr)
            if len(destroy_indices) <= 1:
                continue

            for idx in destroy_indices:
                cur_signals[idx] = copy.deepcopy(cur_signals[idx])

            cur_obj, cur_signals, cur_dist_arr = self.repair1(destroy_indices, cur_signals, best_obj, best_dist_arr)

            if cur_obj >= best_obj:
                if cur_obj > best_obj:
                    no_improve = 0
                    print(f"Iter {t}: Improved from {best_obj:.2f} to {cur_obj:.2f}")
                    if cur_obj >= optimal-1:
                        long_routing = [i for i in range(len(cur_signals)) if cur_dist_arr[i] - self.h_arr[i] >= DETOUR/2]
                        if len(long_routing) == 0:
                            best_obj, best_signals, best_dist_arr = cur_obj, cur_signals, cur_dist_arr
                            break
                        else:
                            all_routing = True
                best_obj, best_signals, best_dist_arr = cur_obj, cur_signals, cur_dist_arr
            else:
                no_improve += 1
                if no_improve == self.max_no_improve:
                    break
        
        print(t, no_improve)
        self.obj, self.signals, self.dist_arr = best_obj, best_signals, best_dist_arr

    # routing에 실패한 signal과 충돌하는 signal들
    def destroy1(self, signals):
        # routing에 실패한 signal 랜덤으로 하나 선택
        fail_routing = [sig for sig in signals.values() if len(sig.layer_routes[self.layer-1]) <= 1]
        if len(fail_routing) == 0:
            return []
        random_sig = random.choice(fail_routing)

        # 선택한 signal과 충돌하는 signal들
        random_sig_route = self.single_routing(random_sig)
        conflict_sigs = self.find_conflict_sigs(random_sig_route, signals)
        if random_sig.idx not in conflict_sigs:
          conflict_sigs += [random_sig.idx]

        return conflict_sigs

    # routing에 실패한 signal과 충돌하는 signal들
    def destroy2(self, signals):
        # routing에 실패한 signal 랜덤으로 하나 선택
        fail_routing = [sig for sig in signals.values() if len(sig.layer_routes[self.layer-1]) <= 1]
        if len(fail_routing) == 0:
            return []
        random_sig = random.choice(fail_routing)

        # 선택한 signal과 충돌하는 signal들
        random_sig_route = self.direct_routing(random_sig)
        conflict_sigs = self.find_conflict_sigs(random_sig_route, signals)
        if random_sig.idx not in conflict_sigs:
          conflict_sigs += [random_sig.idx]

        return conflict_sigs
    
    # routing에 실패한 signal과 충돌하는 signal들 + 근처 signal들
    def destroy3(self, signals):
        # routing에 실패한 signal 랜덤으로 하나 선택
        fail_routing = [sig for sig in signals.values() if len(sig.layer_routes[self.layer-1]) <= 1]
        if len(fail_routing) == 0:
            return []
        random_sig = random.choice(fail_routing)

        # 선택한 signal과 충돌하는 signal들 + 근처 signal들
        random_sig_route = self.single_routing(random_sig)
        conflict_sigs = self.find_conflict_or_neigh_sigs(random_sig_route, signals)
        if random_sig.idx not in conflict_sigs:
          conflict_sigs += [random_sig.idx]
        
        return conflict_sigs
    
    # routing에 실패한 signal과 충돌하는 signal들 + 근처 signal들
    def destroy4(self, signals):
        # routing에 실패한 signal 랜덤으로 하나 선택
        fail_routing = [sig for sig in signals.values() if len(sig.layer_routes[self.layer-1]) <= 1]
        if len(fail_routing) == 0:
            return []
        random_sig = random.choice(fail_routing)

        # 선택한 signal과 충돌하는 signal들 + 근처 signal들
        random_sig_route = self.direct_routing(random_sig)
        conflict_sigs = self.find_conflict_or_neigh_sigs(random_sig_route, signals)
        if random_sig.idx not in conflict_sigs:
          conflict_sigs += [random_sig.idx]
        
        return conflict_sigs

    # detour 많이 하는 signal + shortest path로 갔을 때 충돌하는 signal들
    def destroy5(self, signals, dist_arr):
        # detour 많이 하는 signal 랜덤으로 하나 선택
        long_routing = [i for i in range(len(signals)) if dist_arr[i] - self.h_arr[i] >= DETOUR/2]
        if len(long_routing) == 0:
            return []
        random_sig_i = random.choice(long_routing)
        random_sig = signals[self.idx_arr[random_sig_i]]
        
        # 선택한 signal과 충돌하는 signal들
        random_sig_route = self.single_routing(random_sig)
        conflict_sigs = self.find_conflict_sigs(random_sig_route, signals)
        if random_sig.idx not in conflict_sigs:
          conflict_sigs += [random_sig.idx]

        return conflict_sigs

    # detour 많이 하는 signal + shortest path로 갔을 때 충돌하는 signal들
    def destroy6(self, signals, dist_arr):
        # detour 많이 하는 signal 랜덤으로 하나 선택
        long_routing = [i for i in range(len(signals)) if dist_arr[i] - self.h_arr[i] >= DETOUR/2]
        if len(long_routing) == 0:
            return []
        random_sig_i = random.choice(long_routing)
        random_sig = signals[self.idx_arr[random_sig_i]]
        
        # 선택한 signal과 충돌하는 signal들
        random_sig_route = self.direct_routing(random_sig)
        conflict_sigs = self.find_conflict_sigs(random_sig_route, signals)
        if random_sig.idx not in conflict_sigs:
          conflict_sigs += [random_sig.idx]

        return conflict_sigs
    
    # re-routing
    def repair1(self, destroy_indices, signals, cur_obj, cur_dist_arr):
        layer = self.layer
        itp = self.idx_to_pos
        x_min, x_max, y_min, y_max, N, M = self.cal_N_M_etc(destroy_indices, signals)
        masking_nodes = self.layer_masking(signals, destroy_indices, N, M, x_min, y_min)

        G = np.full(N * M, INF, dtype=np.float64)
        previous = np.full(N * M, -1, dtype=np.int64)

        r = math.ceil(L_L)
        circle_template = L_L_circle_template

        n, rows, cols = masking_nodes.shape

        best_obj = cur_obj
        best_path = {idx: signals[idx].layer_routes[layer-1] for idx in destroy_indices}
        best_dist = cur_dist_arr

        pos = [itp[idx] for idx in destroy_indices]
        base_cur_obj = cur_obj - (self.a1*sum(self.weight[signals[idx].i] for idx in destroy_indices if len(signals[idx].layer_routes[layer-1]) >= 1) 
                                  + self.a2*np.sum(np.maximum(0, cur_dist_arr[pos] - self.h_arr[pos])))

        repair_order = list(range(len(destroy_indices)))

        for iter in range(min(self.ITER_R1, math.factorial(len(destroy_indices)))):
            random.shuffle(repair_order)

            cur_masking_nodes = masking_nodes.copy()
            cur_obj = base_cur_obj
            cur_path = dict()
            cur_dist = cur_dist_arr.copy()

            for i in repair_order:
                masking_nodes_for_i = cur_masking_nodes[i]
                idx = destroy_indices[i]
                sig = signals[idx]

                sx, sy = int(sig.via_coords[layer-1][0] - x_min) // UNIT, int(sig.via_coords[layer-1][1] - y_min) // UNIT
                ex, ey = int(sig.via_coords[layer][0] - x_min) // UNIT, int(sig.via_coords[layer][1] - y_min) // UNIT

                start_idx = sx * M + sy
                end_idx = ex * M + ey
                start_dx, start_dy = 0, 0
                
                # start, end 지점이 마스킹되어 있는 경우 해제  
                # (line to line 3W 간격 유지 목적으로 block했지만, via와 line은 더 근접해도 허용)
                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, sx, sy, math.ceil(V_L))
                target_area = masking_nodes_for_i[x1:x2, y1:y2]
                target_area[V_L_circle_template[tx1:tx2, ty1:ty2]] = 0
                x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, ex, ey, math.ceil(V_L))
                target_area = masking_nodes_for_i[x1:x2, y1:y2]
                target_area[V_L_circle_template[tx1:tx2, ty1:ty2]] = 0

                G.fill(INF)
                previous.fill(-1)

                h = heuristic(sx, sy, ex, ey)
                f = H_COST * h
                G[start_idx] = 0
                queue = [(f, 0, 0, start_idx, sx, sy, start_dx, start_dy)] # f, g, dist, start_idx, start_x, start_y, start_dx, start_dy
                slack_dist = signals[idx].cri_dist1 - np.sum(signals[idx].dist) + signals[idx].dist[layer-1] - h # 현재 레이어의 여유 길이 = 전체 사용 가능 길이 - Placement 길이
                cri_dist = max(h+self.layer_detour_length, h+slack_dist*self.layer_detour_ratio)
                #cri_dist = max(h+self.layer_detour, sig.cri_dist1 - (np.sum(sig.dist) - sig.dist[layer-1]))

                while queue:
                    f, g, d, u, ux, uy, p_dx, p_dy = heappop(queue)
                    if g > G[u]:
                        continue
                    if u == end_idx:
                        break
                            
                    directions_dist = AFTER[(p_dx, p_dy)]
                            
                    push_list = move_improve(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_nodes_for_i, cri_dist, G, previous)
                    for p in push_list:
                        heappush(queue, p)

                # 경로 복원 및 마스킹
                path = reconstruct_and_mask(end_idx, n, i, M, x_min, y_min, UNIT, previous, rows, cols, r, cur_masking_nodes, circle_template)
                path.reverse()

                if u == end_idx:
                    cur_obj += self.a1*self.weight[sig.i]
                    cur_dist[itp[idx]] = d
                else:
                    path = []
                    cur_dist[itp[idx]] = NO_ROUTING
                cur_path[idx] = path

            cur_obj += self.a2*np.sum(np.maximum(0, cur_dist[pos] - self.h_arr[pos]))
            if cur_obj > best_obj:
                best_obj = cur_obj
                best_path = cur_path
                best_dist = cur_dist

        for idx, path in best_path.items():
            signals[idx].layer_routes[layer-1] = np.array(path, dtype=np.float64)

        return best_obj, signals, best_dist

    def single_routing(self, signal):
        N, M, x_min, y_min, layer = self.N, self.M, self.x_min, self.y_min, self.layer

        sx, sy = (int(signal.via_coords[layer-1][0] - x_min)) // UNIT, (int(signal.via_coords[layer-1][1] - y_min)) // UNIT
        ex, ey = (int(signal.via_coords[layer][0] - x_min)) // UNIT, (int(signal.via_coords[layer][1] - y_min)) // UNIT
        cri_dist = signal.cri_dist1

        start_idx = sx * M + sy
        end_idx = ex * M + ey
        start_dx, start_dy = 0, 0

        self.G.fill(INF)       
        self.previous.fill(-1) 
        G = self.G 
        previous = self.previous

        h = heuristic(sx, sy, ex, ey)
        f = H_COST * h
        G[start_idx] = 0
        queue = [(f, 0, start_idx, sx, sy, start_dx, start_dy)] # f, g, t, start_idx, start_x, start_y, start_dx, start_dy

        while queue:
            f, current_dist, u, ux, uy, p_dx, p_dy = heappop(queue)
            if current_dist > G[u]:
                continue
            if u == end_idx:
                break
                    
            directions_dist = AFTER[(p_dx, p_dy)]
            push_list = move_for_single_routing(directions_dist, p_dx, p_dy, u, ux, uy, ex, ey, N, M, current_dist, cri_dist, G, previous)
            for p in push_list:
                heappush(queue, p)

        path = []
        cur = end_idx
        while cur != -1:
            cx, cy = divmod(cur, M)
            path.append([cx * UNIT + x_min, cy * UNIT + y_min])  # 좌표로 변환
            cur = previous[cur]
        path.reverse()

        if u == end_idx:
            return np.array(path, dtype=np.float64)
        else:
            return []
        
    def direct_routing(self, signal):
        N, M, x_min, y_min, layer = self.N, self.M, self.x_min, self.y_min, self.layer

        sx, sy = (int(signal.via_coords[layer-1][0] - x_min)) // UNIT, (int(signal.via_coords[layer-1][1] - y_min)) // UNIT
        ex, ey = (int(signal.via_coords[layer][0] - x_min)) // UNIT, (int(signal.via_coords[layer][1] - y_min)) // UNIT
        cri_dist = signal.cri_dist1

        start_idx = sx * M + sy
        end_idx = ex * M + ey
        start_dx, start_dy = 0, 0

        self.G.fill(INF)       
        self.previous.fill(-1) 
        G = self.G 
        previous = self.previous

        h = heuristic(sx, sy, ex, ey)
        f = H_COST * h
        G[start_idx] = 0
        queue = [(f, 0, start_idx, sx, sy, start_dx, start_dy)] # f, g, t, start_idx, start_x, start_y, start_dx, start_dy

        while queue:
            f, current_dist, u, ux, uy, p_dx, p_dy = heappop(queue)
            if current_dist > G[u]:
                continue
            if u == end_idx:
                break
                    
            directions_dist = AFTER[(p_dx, p_dy)]
                    
            push_list = move_for_direct_routing(directions_dist, p_dx, p_dy, u, ux, uy, ex, ey, N, M, current_dist, cri_dist, G, previous)
            for p in push_list:
                heappush(queue, p)

        path = []
        cur = end_idx
        while cur != -1:
            cx, cy = divmod(cur, M)
            path.append([cx * UNIT + x_min, cy * UNIT + y_min])  # 좌표로 변환
            cur = previous[cur]
        path.reverse()

        if u == end_idx:
            return np.array(path, dtype=np.float64)
        else:
            return []
        
    def find_conflict_sigs(self, route, signals):
        conflict_sigs = []

        if len(route) == 0:
            return conflict_sigs
        
        for idx, sig in signals.items():
            if len(sig.layer_routes[self.layer-1]) <= 1:
                if not bounding_box_far(route[0], route[-1], sig.via_coords[self.layer-1], sig.via_coords[self.layer]):
                    conflict_sigs.append(idx)
            elif check_conflict(route, sig.layer_routes[self.layer-1]):
                conflict_sigs.append(idx)
        
        return conflict_sigs
    
    def find_conflict_or_neigh_sigs(self, route, signals):
        conflict_sigs = []

        if len(route) == 0:
            return conflict_sigs
        
        for idx, sig in signals.items():
            if len(sig.layer_routes[self.layer-1]) <= 1:
                if not bounding_box_far(route[0], route[-1], sig.via_coords[self.layer-1], sig.via_coords[self.layer]):
                    conflict_sigs.append(idx)
            elif not bounding_box_far(route[0], route[-1], sig.via_coords[self.layer-1], sig.via_coords[self.layer], 0):
                conflict_sigs.append(idx)
            elif check_conflict(route, sig.layer_routes[self.layer-1]):
                conflict_sigs.append(idx)
        
        return conflict_sigs

    def preprocess_layer1_arr(self, x_min, y_min):
        base_x_arr = self.result_data['tsv_x'].copy().values 
        base_y_arr = self.result_data['tsv_y'].copy().values
        via1_x_arr = self.result_data['via1_x'].copy().values 
        via1_y_arr = self.result_data['via1_y'].copy().values
        dummy_x_arr = self.origin_data['tsv_x'].copy().values
        dummy_y_arr = self.origin_data['tsv_y'].copy().values
        for i in range(len(self.result_data)):
            base_x_arr[i] = int((base_x_arr[i] - x_min) // UNIT)
            base_y_arr[i] = int((base_y_arr[i] - y_min) // UNIT)
            via1_x_arr[i] = int((via1_x_arr[i] - x_min) // UNIT)
            via1_y_arr[i] = int((via1_y_arr[i] - y_min) // UNIT)
        for i in range(len(self.origin_data)):
            dummy_x_arr[i] = int((dummy_x_arr[i] - x_min) // UNIT)
            dummy_y_arr[i] = int((dummy_y_arr[i] - y_min) // UNIT)
        return base_x_arr, base_y_arr, via1_x_arr, via1_y_arr, dummy_x_arr, dummy_y_arr

    def preprocess_layer2_arr(self, x_min, y_min):
        via1_x_arr = self.result_data['via1_x'].copy().values 
        via1_y_arr = self.result_data['via1_y'].copy().values
        via2_x_arr = self.result_data['via2_x'].copy().values
        via2_y_arr = self.result_data['via2_y'].copy().values
        for i in range(len(self.result_data)):
            via1_x_arr[i] = int((via1_x_arr[i] - x_min) // UNIT)
            via1_y_arr[i] = int((via1_y_arr[i] - y_min) // UNIT)
            via2_x_arr[i] = int((via2_x_arr[i] - x_min) // UNIT)
            via2_y_arr[i] = int((via2_y_arr[i] - y_min) // UNIT)
        return via1_x_arr, via1_y_arr, via2_x_arr, via2_y_arr
    
    def preprocess_layer3_arr(self, x_min, y_min):
        via2_x_arr = self.result_data['via2_x'].copy().values
        via2_y_arr = self.result_data['via2_y'].copy().values
        via3_x_arr = self.result_data['via3_x'].copy().values 
        via3_y_arr = self.result_data['via3_y'].copy().values
        for i in range(len(self.result_data)):
            via2_x_arr[i] = int((via2_x_arr[i] - x_min) // UNIT)
            via2_y_arr[i] = int((via2_y_arr[i] - y_min) // UNIT)
            via3_x_arr[i] = int((via3_x_arr[i] - x_min) // UNIT)
            via3_y_arr[i] = int((via3_y_arr[i] - y_min) // UNIT)
        return via2_x_arr, via2_y_arr, via3_x_arr, via3_y_arr
    
    def preprocess_layer4_arr(self, x_min, y_min):
        via3_x_arr = self.result_data['via3_x'].copy().values 
        via3_y_arr = self.result_data['via3_y'].copy().values
        via4_x_arr = self.result_data['bump_x_post'].copy().values
        via4_y_arr = self.result_data['bump_y_post'].copy().values
        dummy_x_arr = self.pkg_candidate_data['bump_x'].copy().values
        dummy_y_arr = self.pkg_candidate_data['bump_y'].copy().values
        for i in range(len(self.result_data)):
            via3_x_arr[i] = int((via3_x_arr[i] - x_min) // UNIT)
            via3_y_arr[i] = int((via3_y_arr[i] - y_min) // UNIT)
            via4_x_arr[i] = int((via4_x_arr[i] - x_min) // UNIT)
            via4_y_arr[i] = int((via4_y_arr[i] - y_min) // UNIT)
        for i in range(len(self.pkg_candidate_data)):
            dummy_x_arr[i] = int((dummy_x_arr[i] - x_min) // UNIT)
            dummy_y_arr[i] = int((dummy_y_arr[i] - y_min) // UNIT)
        return via3_x_arr, via3_y_arr, via4_x_arr, via4_y_arr, dummy_x_arr, dummy_y_arr

    def cal_N_M_etc(self, indices, signals):
        layer = self.layer
        total_coords = len(indices) * 2
        x_coords = np.empty(total_coords, dtype=np.float64)
        y_coords = np.empty(total_coords, dtype=np.float64)
        for k, i in enumerate(indices):
            sig = signals[i]
            x_coords[k * 2] = sig.via_coords[layer-1][0]
            x_coords[k * 2 + 1] = sig.via_coords[layer][0]
            y_coords[k * 2] = sig.via_coords[layer-1][1]
            y_coords[k * 2 + 1] = sig.via_coords[layer][1]
        PADDING = 100
        x_min = np.min(x_coords) - PADDING
        x_max = np.max(x_coords) + PADDING
        y_min = np.min(y_coords) - PADDING
        y_max = np.max(y_coords) + PADDING
        # clamp local window to the global routing grid (layout bounds)
        x_min = max(x_min, self.x_min)
        y_min = max(y_min, self.y_min)
        x_max = min(x_max, self.x_min + self.N * UNIT)
        y_max = min(y_max, self.y_min + self.M * UNIT)
        N = int((x_max - x_min) // UNIT)
        M = int((y_max - y_min) // UNIT)
        return x_min, x_max, y_min, y_max, N, M

    def layer_masking(self, signals, target_signals, N, M, x_min, y_min):
        layer = self.layer
        masking_nodes = np.zeros((len(target_signals), N, M), dtype=np.int8)

        # masking route
        for idx, sig in signals.items():
            if idx not in target_signals:
                route = sig.layer_routes[layer-1]
                if len(route) <= 1:
                    continue
                masking_nodes = masking_route(masking_nodes, route, x_min, y_min)

        if layer == 1:
            # masking via1 & dummy
            base_x_arr, base_y_arr, via1_x_arr, via1_y_arr, dummy_x_arr, dummy_y_arr = self.preprocess_layer1_arr(x_min, y_min)
            masking_nodes = masking_layer1_for_improve(masking_nodes, self.idx_arr, base_x_arr, base_y_arr, via1_x_arr, via1_y_arr, dummy_x_arr, dummy_y_arr, target_signals)
        elif layer == 2:
            # masking via1 & via2
            via1_x_arr, via1_y_arr, via2_x_arr, via2_y_arr = self.preprocess_layer2_arr(x_min, y_min)
            masking_nodes = masking_layer2_for_improve(masking_nodes, self.idx_arr, via1_x_arr, via1_y_arr, via2_x_arr, via2_y_arr, target_signals)
        elif layer == 3:
            # masking via2 & via3
            via2_x_arr, via2_y_arr, via3_x_arr, via3_y_arr = self.preprocess_layer3_arr(x_min, y_min)
            masking_nodes = masking_layer3_for_improve(masking_nodes, self.idx_arr, via2_x_arr, via2_y_arr, via3_x_arr, via3_y_arr, target_signals)
        elif layer == 4:
            # masking via3 & via4 & dummy
            via3_x_arr, via3_y_arr, via4_x_arr, via4_y_arr, dummy_x_arr, dummy_y_arr = self.preprocess_layer4_arr(x_min, y_min)
            masking_nodes = masking_layer4_for_improve(masking_nodes, self.idx_arr, via3_x_arr, via3_y_arr, via4_x_arr, via4_y_arr, dummy_x_arr, dummy_y_arr, target_signals)

        return masking_nodes

@njit(fastmath=True, boundscheck=False)
def move_improve(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_node, cri_dist, G, previous):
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
            push_list.append((f, new_g, new_d, v, cx, cy, dx, dy))

    return push_list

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