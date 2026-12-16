from new_setting import *
from new_function import *

class Result_final:
    def __init__(self, matchs, mid_x_array, mid_y_array, available_point, eligibility_dict, max_iter, parameter, step):
        self.matchs = matchs

        self.partitions = np.array([m.partition for m in matchs])
        neigh_box_size = parameter.neigh_box_size
        neigh_matrix = np.zeros((len(matchs), len(matchs)))
        for i in range(len(matchs)):
            i_x, i_y = matchs[i].st_coor
            for j in range(len(matchs)):
                j_x, j_y = matchs[j].st_coor
                if (j_x > i_x - neigh_box_size / 2) and (j_x < i_x + neigh_box_size / 2) and (j_y > i_y - neigh_box_size / 2) and (j_y < i_y + neigh_box_size / 2):
                    neigh_matrix[i][j] = 1
        self.neigh_matrix = neigh_matrix
        self.st_coords = np.array([m.st_coor for m in matchs])
        self.end_coords = np.array([m.end_coor for m in matchs])
        self.groups = np.array([m.group for m in matchs], dtype=np.int64)

        self.num_matchs = len(matchs)
        self.mid_x_array = mid_x_array
        self.mid_y_array = mid_y_array
        self.available_point = available_point
        self.available_match_point = self.compute_available_match_point(matchs)
        self.mid_to_available_point = {p: i for i, p in enumerate(available_point)}
        for s, pts in eligibility_dict.items():
            eligibility_dict[s] = set(pts)
        self.eligibility_dict = eligibility_dict
        self.max_iter = max_iter

        # parameter
        self.parameter = parameter
        self.x_gridline = parameter.x_gridline
        self.y_gridline = parameter.y_gridline
        self.stop_iteration = parameter.stop_iteration
        self.print_iteration = parameter.print_iteration
        self.destroy_dist1 = parameter.destroy_dist1
        self.destroy_num1 = parameter.destroy_num1
        self.destroy_dist2 = parameter.destroy_dist2
        self.destroy_num2 = parameter.destroy_num2
        self.greedy_repeat_run = parameter.greedy_repeat_run
        self.a1 = parameter.a1
        self.a2 = parameter.a2
        self.a4 = parameter.a4
        if step == 1:
            self.w1 = parameter.b1
            self.w2 = parameter.b2
        elif step == 2:
            self.w1 = parameter.c1
            self.w2 = parameter.c2
        elif step == 3:
            self.w1 = parameter.d1
            self.w2 = parameter.d2

        # pkg 관련
        available_pkg_point = make_patten_c(parameter.nb_x_gridline, parameter.nb_y_gridline)
        self.available_pkg_point = sorted(available_pkg_point)
        pkg_x_array, pkg_y_array = zip(*[get_coord(point, len(self.x_gridline)) for point in self.available_pkg_point])
        self.pkg_x_array = np.array([self.x_gridline[x] for x in pkg_x_array])
        self.pkg_y_array = np.array([self.y_gridline[y] for y in pkg_y_array])
        p = parameter
        beta1 = getattr(p, 'beta1', 0) or 0
        dist_list = [[0.0, 0.0]]
        for i in range(1, 6):
            g_max = getattr(p, f'g{i}_max', 0) or 0
            skew_ratio = getattr(p, f'skew_ratio_g{i}', 0) or 0
            denom = skew_ratio + beta1
            if g_max == 0 or denom == 0:
                g_min = 0.0
            else:
                g_min = g_max / denom      
            dist_list.append([g_min, g_max])
        dist_arr = np.array(dist_list, dtype=np.float64)
        self.g_range = dist_arr[self.groups]

        # obj
        self.obj = self.cal_obj(matchs)

    def cal_obj(self, matchs):
        neigh_matrix = self.neigh_matrix
        st_coords = self.st_coords
        mid_coords = np.array([m.mid_coor for m in matchs])
        end_coords = self.end_coords
        obj1_1 = count_crossings(st_coords, mid_coords)
        obj1_2 = count_crossings(mid_coords, end_coords)
        obj2_1 = count_direction_conflict(neigh_matrix, st_coords, mid_coords)
        obj2_2 = count_direction_conflict(neigh_matrix, mid_coords, end_coords)
        obj4_1 = sum_of_min_segment_dists(st_coords, mid_coords)
        obj4_2 = sum_of_min_segment_dists(mid_coords, end_coords)
        return self.a1 * (self.w1*obj1_1 + self.w2*obj1_2) + self.a2 * (self.w1*obj2_1 + self.w2*obj2_2) + self.a4 * (self.w1*obj4_1 + self.w2*obj4_2)
    
    def cal_obj_with_new_mid_coords(self, mid_coords):
        neigh_matrix = self.neigh_matrix
        st_coords = self.st_coords
        end_coords = self.end_coords
        obj1_1 = count_crossings(st_coords, mid_coords)
        obj1_2 = count_crossings(mid_coords, end_coords)
        obj2_1 = count_direction_conflict(neigh_matrix, st_coords, mid_coords)
        obj2_2 = count_direction_conflict(neigh_matrix, mid_coords, end_coords)
        obj4_1 = sum_of_min_segment_dists(st_coords, mid_coords)
        obj4_2 = sum_of_min_segment_dists(mid_coords, end_coords)
        return self.a1 * (self.w1*obj1_1 + self.w2*obj1_2) + self.a2 * (self.w1*obj2_1 + self.w2*obj2_2) + self.a4 * (self.w1*obj4_1 + self.w2*obj4_2)

    def cal_obj_with_one_coord(self, mid_coords, i):
        target_neigh_matrix = self.neigh_matrix[i]
        st_coords = self.st_coords
        end_coords = self.end_coords
        obj1_1 = count_crossings_with_one_coord(st_coords, mid_coords, i)
        obj1_2 = count_crossings_with_one_coord(mid_coords, end_coords, i)
        obj2_1 = count_direction_conflict_with_one_coord(target_neigh_matrix, st_coords, mid_coords, i)
        obj2_2 = count_direction_conflict_with_one_coord(target_neigh_matrix, mid_coords, end_coords, i)
        obj4_1 = sum_of_min_segment_dists_with_one_coord(st_coords, mid_coords, i)
        obj4_2 = sum_of_min_segment_dists_with_one_coord(mid_coords, end_coords, i)
        return self.a1 * (self.w1*obj1_1 + self.w2*obj1_2) + self.a2 * (self.w1*obj2_1 + self.w2*obj2_2) + self.a4 * (self.w1*obj4_1 + self.w2*obj4_2)
    
    def cal_obj1_1(self, matchs):
        st_coords = self.st_coords
        mid_coords = np.array([m.mid_coor for m in matchs])
        return count_crossings(st_coords, mid_coords)
    
    def cal_obj1_2(self, matchs):
        mid_coords = np.array([m.mid_coor for m in matchs])
        end_coords = self.end_coords
        return count_crossings(mid_coords, end_coords)
    
    def cal_obj2_1(self, matchs):
        neigh_matrix = self.neigh_matrix
        st_coords = self.st_coords
        mid_coords = np.array([m.mid_coor for m in matchs])
        return count_direction_conflict(neigh_matrix, st_coords, mid_coords)
    
    def cal_obj2_2(self, matchs):
        neigh_matrix = self.neigh_matrix
        mid_coords = np.array([m.mid_coor for m in matchs])
        end_coords = self.end_coords
        return count_direction_conflict(neigh_matrix, mid_coords, end_coords)
    
    def cal_obj4_1(self, matchs):
        st_coords = self.st_coords
        mid_coords = np.array([m.mid_coor for m in matchs])
        return sum_of_min_segment_dists(st_coords, mid_coords)
    
    def cal_obj4_2(self, matchs):
        mid_coords = np.array([m.mid_coor for m in matchs])
        end_coords = self.end_coords
        return sum_of_min_segment_dists(mid_coords, end_coords)
    
    def compute_available_match_point(self, matchs):
        available_match_point = self.available_point[:]
        for match in matchs:
            try:
                available_match_point.remove(match.mid)
            except:
                pass # 1대2 관계에서는 같은 point가 두 번 제거될 수 있어 에러가 발생할 수 있음
        return available_match_point

    def LNS(self):
        best_obj, best_matchs, best_available_match_point = self.obj, self.matchs, self.available_match_point
        no_improve = 0
        stop_iter, last_print_iter, print_iter = self.stop_iteration, - self.print_iteration, self.print_iteration
        destroy_dist1, destroy_num1, destroy_dist2, destroy_num2 = self.destroy_dist1, self.destroy_num1, self.destroy_dist2, self.destroy_dist2

        xp.lns_start(best_obj)  # [revision]

        for t in range(self.max_iter):
            cur_matchs, cur_available_match_point = best_matchs[:], best_available_match_point[:]
            r = random.random()
            if r < 1/8:
                destroy_indices = self.destroy1_1(cur_matchs)
            elif r < 2/8:
                destroy_indices = self.destroy1_2(cur_matchs)
            elif r < 3/8:
                destroy_indices = self.destroy2_1(cur_matchs, destroy_num1, destroy_dist1)
            elif r < 4/8:
                destroy_indices = self.destroy2_2(cur_matchs, destroy_num1, destroy_dist1)
            elif r < 5/8:
                destroy_indices = self.destroy2_1(cur_matchs, destroy_num2, destroy_dist2)
            elif r < 6/8:
                destroy_indices = self.destroy2_2(cur_matchs, destroy_num2, destroy_dist2)
            elif r < 7/8:
                destroy_indices = self.destroy3_1(cur_matchs)
            else:
                destroy_indices = self.destroy3_2(cur_matchs)
            if len(destroy_indices) == 0:
                continue

            for i in destroy_indices:
                cur_matchs[i] = best_matchs[i].copy() # destroy할 조합만 copy
                cur_available_match_point.append(cur_matchs[i].mid)

            cur_matchs, cur_obj, cur_available_match_point = self.repair1(cur_matchs, cur_available_match_point, destroy_indices)

            xp.lns_iter(t, cur_obj, best_obj)  # [revision]
            if cur_obj < best_obj:
                #if t - last_print_iter >= print_iter:  # print_iter회 이상 차이날 때만 출력
                    #print(f"Iter {t}: Improved from {best_obj:.2f} to {cur_obj:.2f}")
                    #last_print_iter = t
                if cur_obj <= best_obj - 0.5:
                    no_improve = 0
                else:
                    no_improve += 1
                best_obj, best_matchs, best_available_match_point = cur_obj, cur_matchs, cur_available_match_point
                
            else:
                no_improve += 1

            if no_improve == stop_iter:
                #print("early stop!")
                break

        xp.lns_end(locals().get('t'), no_improve, self.max_iter, stop_iter, best_obj)  # [revision]

        self.obj = best_obj
        self.matchs = best_matchs
        self.available_match_point = best_available_match_point
        return best_obj, best_matchs, best_available_match_point
    
    def destroy1_1(self, matchs): # 꼬임 관계에 있는 match들
        st_coords = self.st_coords
        mid_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            mid_coords[i][0], mid_coords[i][1] = m.mid_coor

        while True:
            selected_idx = random.randint(0, self.num_matchs - 1)
            destroy_indices = find_crossing_indices(st_coords, mid_coords, selected_idx)
            if destroy_indices:
                return destroy_indices
    
    def destroy1_2(self, matchs): # 꼬임 관계에 있는 match들
        mid_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            mid_coords[i][0], mid_coords[i][1] = m.mid_coor
        end_coords = self.end_coords

        while True:
            selected_idx = random.randint(0, self.num_matchs - 1)
            destroy_indices = find_crossing_indices(mid_coords, end_coords, selected_idx)
            if destroy_indices:
                return destroy_indices
    
    def destroy2_1(self, matchs, extra_k, dist_thresh): # 꼬임 관계에 있는 match들 + 근처 extra_k개 match들
        st_coords = self.st_coords
        mid_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            mid_coords[i][0], mid_coords[i][1] = m.mid_coor

        while True:
            s = random.randint(0, self.num_matchs - 1)
            destroy = set(find_crossing_indices(st_coords, mid_coords, s))
            len_d = len(destroy)
            if len_d == 0:
                continue

            dists = np.linalg.norm(st_coords - st_coords[s], axis=1)
            neighbors = np.argsort(dists)
            for i in neighbors:
                if i != s and i not in destroy and dists[i] < dist_thresh:
                    destroy.add(i)
                    if len(destroy) >= len_d + extra_k:
                        break
            return list(destroy)

    def destroy2_2(self, matchs, extra_k, dist_thresh): # 꼬임 관계에 있는 match들 + 근처 extra_k개 match들
        mid_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            mid_coords[i][0], mid_coords[i][1] = m.mid_coor
        end_coords = self.end_coords

        while True:
            s = random.randint(0, self.num_matchs - 1)
            destroy = set(find_crossing_indices(mid_coords, end_coords, s))
            len_d = len(destroy)
            if len_d == 0:
                continue

            dists = np.linalg.norm(mid_coords - mid_coords[s], axis=1)
            neighbors = np.argsort(dists)
            for i in neighbors:
                if i != s and i not in destroy and dists[i] < dist_thresh:
                    destroy.add(i)
                    if len(destroy) >= len_d + extra_k:
                        break
            return list(destroy)
              
    def destroy3_1(self, matchs): # 꼬임관계 + 상하좌우 유지 안됨
        st_coords = self.st_coords
        mid_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            mid_coords[i][0], mid_coords[i][1] = m.mid_coor
        partitions = self.partitions
        
        while True:
            s = random.randint(0, self.num_matchs - 1)

            crossing = find_crossing_indices(st_coords, mid_coords, s)
            if crossing:
                direction = find_direction_conflict_indices(partitions, st_coords, mid_coords, s)
                destroy_indices = list(set(crossing) | set(direction))
                return destroy_indices
    
    def destroy3_2(self, matchs): # 꼬임관계 + 상하좌우 유지 안됨
        mid_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            mid_coords[i][0], mid_coords[i][1] = m.mid_coor
        end_coords = self.end_coords
        partitions = self.partitions
        
        while True:
            s = random.randint(0, self.num_matchs - 1)

            crossing = find_crossing_indices(mid_coords, end_coords, s)
            if crossing:
                direction = find_direction_conflict_indices(partitions, mid_coords, end_coords, s)
                destroy_indices = list(set(crossing) | set(direction))
                return destroy_indices

    def repair1(self, matchs, available_match_point, destroy_indices): # greedy random sequential
        num_trials = self.greedy_repeat_run

        mid_x, mid_y = self.mid_x_array, self.mid_y_array
        best_obj = float('inf')
        best_matchs = None
        best_available = None

        # 원본 coords, matchs 보존
        base_mid_coords = np.array([m.mid_coor for m in matchs])

        for _ in range(num_trials):
            # 1) 상태 복사
            cur_matchs = matchs[:]
            for i in destroy_indices:
                cur_matchs[i] = matchs[i].copy() # destroy할 조합만 copy
            cur_available = set(available_match_point)
            mid_coords = base_mid_coords.copy()

            # 2) 순서 결정: 항상 destroy_indices[0]을 첫 번째로
            first = destroy_indices[0]
            rest = destroy_indices[1:]
            # rest가 비어있으면 그냥 [first]만 남음
            shuffled_rest = random.sample(rest, len(rest))
            order = [first] + shuffled_rest
            for i in order:
                eligible = self.eligibility_dict[cur_matchs[i].st]
                points = list(cur_available & eligible)
                if not points:
                    # 이 trial 실패
                    break

                # Greedy: Obj 최소화 선택
                min_obj, sel_p = float('inf'), None
                for p in points:
                    idx = self.mid_to_available_point[p]
                    mid_coords[i] = (mid_x[idx], mid_y[idx])
                    obj = self.cal_obj_with_one_coord(mid_coords, i)
                    if obj < min_obj:
                        min_obj, sel_p = obj, p
                        
                # 반영
                cur_available.remove(sel_p)
                sel_idx = self.mid_to_available_point[sel_p]
                cur_matchs[i].mid = sel_p
                cur_matchs[i].mid_coor = (mid_x[sel_idx], mid_y[sel_idx])
                mid_coords[i] = cur_matchs[i].mid_coor
            else:
                # 모든 i 처리 성공 시 최종 Obj 계산
                obj = self.cal_obj_with_new_mid_coords(mid_coords)
                if obj < best_obj:
                    best_obj = obj
                    best_matchs = cur_matchs
                    best_available = cur_available

        # 실패한 경우 원본 그대로 반환
        if best_matchs is None:
            return matchs, 999999, available_match_point
        return best_matchs, best_obj, list(best_available)

class Match_final:
    __slots__ = ['st', 'mid', 'end', 'group', 'partition', 'st_coor', 'mid_coor', 'end_coor', 'net_name']

    def __init__(self, st, mid, end, group, partition, st_coor, mid_coor, end_coor, net_name):
        self.st = st
        self.mid = mid
        self.end = end
        self.group = group
        self.partition = partition
        self.st_coor = st_coor
        self.end_coor = end_coor
        self.mid_coor = mid_coor
        self.net_name = net_name
    
    def copy(self):
        return Match_final(self.st, self.mid, self.end, self.group, self.partition, self.st_coor, self.mid_coor, self.end_coor, self.net_name)

@njit(fastmath=True)
def point_to_segment_dist_sq(px, py, x1, y1, x2, y2):
    """
    점과 선분 사이의 최단 거리의 '제곱'을 반환합니다. 
    (sqrt 연산을 없애 연산 속도를 극대화했습니다!)
    """
    l2 = (x1 - x2)**2 + (y1 - y2)**2
    if l2 == 0: # 선분의 길이가 0인 경우 (그냥 점)
        return (px - x1)**2 + (py - y1)**2
    
    # 벡터 투영(Projection)으로 선분 위 가장 가까운 지점(비율 t) 찾기
    t = max(0.0, min(1.0, ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / l2))
    
    proj_x = x1 + t * (x2 - x1)
    proj_y = y1 + t * (y2 - y1)
    
    return (px - proj_x)**2 + (py - proj_y)**2

@njit
def is_crossing(a1, a2, b1, b2):
    # bounding box가 겹치는지 먼저 검사
    if max(a1[0], a2[0]) < min(b1[0], b2[0]) or max(b1[0], b2[0]) < min(a1[0], a2[0]):
        return False
    if max(a1[1], a2[1]) < min(b1[1], b2[1]) or max(b1[1], b2[1]) < min(a1[1], a2[1]):
        return False
    
    ccw1 = (a2[0] - a1[0]) * (b1[1] - a1[1]) - (a2[1] - a1[1]) * (b1[0] - a1[0])
    ccw2 = (a2[0] - a1[0]) * (b2[1] - a1[1]) - (a2[1] - a1[1]) * (b2[0] - a1[0])
    ccw3 = (b2[0] - b1[0]) * (a1[1] - b1[1]) - (b2[1] - b1[1]) * (a1[0] - b1[0])
    ccw4 = (b2[0] - b1[0]) * (a2[1] - b1[1]) - (b2[1] - b1[1]) * (a2[0] - b1[0])
    
    return ccw1 * ccw2 < 0 and ccw3 * ccw4 < 0

@njit
def is_crossing_(a1, a2, b1, b2):
    # bounding box가 겹치는지 먼저 검사
    if max(a1[0], a2[0]) < min(b1[0], b2[0]) or max(b1[0], b2[0]) < min(a1[0], a2[0]):
        return False
    if max(a1[1], a2[1]) < min(b1[1], b2[1]) or max(b1[1], b2[1]) < min(a1[1], a2[1]):
        return False
    
    ccw1 = (a2[0] - a1[0]) * (b1[1] - a1[1]) - (a2[1] - a1[1]) * (b1[0] - a1[0])
    ccw2 = (a2[0] - a1[0]) * (b2[1] - a1[1]) - (a2[1] - a1[1]) * (b2[0] - a1[0])
    ccw3 = (b2[0] - b1[0]) * (a1[1] - b1[1]) - (b2[1] - b1[1]) * (a1[0] - b1[0])
    ccw4 = (b2[0] - b1[0]) * (a2[1] - b1[1]) - (b2[1] - b1[1]) * (a2[0] - b1[0])
    
    if ccw1 * ccw2 <= 0 and ccw3 * ccw4 <= 0: ## 수정
        return True

    r_a_sq = VIA/2 ** 2
    r_b_sq = VIA/2 ** 2
    
    # Via A가 Line B를 건드렸는가?
    if point_to_segment_dist_sq(a1[0], a1[1], b1[0], b1[1], b2[0], b2[1]) <= r_a_sq: return True
    if point_to_segment_dist_sq(a2[0], a2[1], b1[0], b1[1], b2[0], b2[1]) <= r_a_sq: return True
    
    # Via B가 Line A를 건드렸는가?
    if point_to_segment_dist_sq(b1[0], b1[1], a1[0], a1[1], a2[0], a2[1]) <= r_b_sq: return True
    if point_to_segment_dist_sq(b2[0], b2[1], a1[0], a1[1], a2[0], a2[1]) <= r_b_sq: return True
    
    # (뼈대에는 안 닿았지만 뚱뚱한 원끼리 스치는 경우를 잡아냅니다)
    r_sum_sq = (VIA/2 + VIA/2) ** 2
    if (a1[0] - b1[0])**2 + (a1[1] - b1[1])**2 <= r_sum_sq: return True
    if (a1[0] - b2[0])**2 + (a1[1] - b2[1])**2 <= r_sum_sq: return True
    if (a2[0] - b1[0])**2 + (a2[1] - b1[1])**2 <= r_sum_sq: return True
    if (a2[0] - b2[0])**2 + (a2[1] - b2[1])**2 <= r_sum_sq: return True

    return False

@njit(parallel=True)
def count_crossings(st_coords, end_coords):
    n = len(st_coords)
    result = np.zeros(n, dtype=np.int32)  # 각 i에 대한 교차 수 (병렬화 위해)

    for i in prange(n):
        count = 0
        for j in range(i + 1, n):
            if is_crossing(st_coords[i], end_coords[i], st_coords[j], end_coords[j]):
                count += 1
        result[i] = count

    return np.sum(result)

@njit
def count_crossings_with_one_coord(st_coords, end_coords, one):
    n = len(st_coords)
    result = 0

    target_st, target_end = st_coords[one], end_coords[one]

    for i in range(n):
        if is_crossing(st_coords[i], end_coords[i], target_st, target_end):
            result += 1

    return result

@njit
def find_crossing_indices(st_coords, end_coords, selected_idx):
    result = [selected_idx]
    a1 = st_coords[selected_idx]
    a2 = end_coords[selected_idx]

    for i in range(st_coords.shape[0]):
        if i == selected_idx:
            continue
        if is_crossing(a1, a2, st_coords[i], end_coords[i]):
            result.append(i)

    return result

@njit
def check_partition(x, y):
    if y > 0:
        if x < -1900:
            return 1
        elif x < -200:
            return 2
        elif x < 200:
            return 3
        elif x < 1900:
            return 4
        else:
            return 5
    else:
        return 6

@njit
def is_direction_conflict(a1, a2, b1, b2):
    return (b1[0] - a1[0]) * (b2[0] - a2[0]) < 0 or (b1[1] - a1[1]) * (b2[1] - a2[1]) < 0

@njit(parallel=True)
def count_direction_conflict(neigh_matrix, st_coords, end_coords):
    n = len(st_coords)
    result = np.zeros(n, dtype=np.int32)  # 각 i에 대한 교차 수 (병렬화 위해)

    for i in prange(n):
        count = 0
        for j in range(i + 1, n):
            if neigh_matrix[i][j] == 1 and is_direction_conflict(st_coords[i], end_coords[i], st_coords[j], end_coords[j]):
                count += 1
        result[i] = count

    return np.sum(result)

@njit(parallel=True)
def count_direction_conflict__(partitions, st_coords, end_coords):
    n = len(st_coords)
    result = np.zeros(n, dtype=np.int32)  # 각 i에 대한 교차 수 (병렬화 위해)

    for i in prange(n):
        count = 0
        for j in range(i + 1, n):
            if partitions[i] == partitions[j] and is_direction_conflict(st_coords[i], end_coords[i], st_coords[j], end_coords[j]):
                count += 1
        result[i] = count

    return np.sum(result)

@njit
def count_direction_conflict_with_one_coord(target_neigh_matrix, st_coords, end_coords, one):
    n = len(st_coords)
    result = 0

    target_st, target_end = st_coords[one], end_coords[one]

    for i in range(n):
        if target_neigh_matrix[i] and is_direction_conflict(st_coords[i], end_coords[i], target_st, target_end):
            result += 1

    return result

@njit
def count_direction_conflict_with_one_coord__(partitions, st_coords, end_coords, one):
    n = len(st_coords)
    result = 0

    target_partitions, target_st, target_end = partitions[one], st_coords[one], end_coords[one]

    for i in range(n):
        if partitions[i] == target_partitions and is_direction_conflict(st_coords[i], end_coords[i], target_st, target_end):
            result += 1

    return result

@njit
def find_direction_conflict_indices(partitions, st_coords, end_coords, selected_idx):
    result = []
    a1 = st_coords[selected_idx]
    a2 = end_coords[selected_idx]

    for i in range(st_coords.shape[0]):
        if i == selected_idx:
            continue
        if partitions[selected_idx] == partitions[i] and is_direction_conflict(a1, a2, st_coords[i], end_coords[i]):
            result.append(i)

    return result

@njit
def point_to_segment_dist(p, a, b):
    # 선분 a-b에 대한 projection
    apx, apy = p[0] - a[0], p[1] - a[1]
    abx, aby = b[0] - a[0], b[1] - a[1]
    ab2 = abx**2 + aby**2
    t = (apx * abx + apy * aby) / ab2
    t = max(0.0, min(1.0, t))
    proj_x = a[0] + t * abx
    proj_y = a[1] + t * aby
    dx, dy = p[0] - proj_x, p[1] - proj_y
    return np.sqrt(dx**2 + dy**2)

@njit
def euclidean_dist(p1, p2):
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return np.sqrt(dx * dx + dy * dy)

@njit
def segment_to_segment_dist(a1, a2, b1, b2):
    if np.all(a1 == a2) or np.all(b1 == b2):
    # 둘 중 하나가 길이 0 선분이면 시작점 간 거리만으로 계산
        return euclidean_dist(a1, b1)
    
    if is_crossing(a1, a2, b1, b2):
        return 0 #-10
    
    d1 = point_to_segment_dist(a1, b1, b2)
    d2 = point_to_segment_dist(a2, b1, b2)
    d3 = point_to_segment_dist(b1, a1, a2)
    d4 = point_to_segment_dist(b2, a1, a2)
    return min(d1, d2, d3, d4)

@njit
def bounding_box_far(a1, a2, b1, b2, threshold=100.0):
    min_ax, max_ax = min(a1[0], a2[0]), max(a1[0], a2[0])
    min_ay, max_ay = min(a1[1], a2[1]), max(a1[1], a2[1])
    min_bx, max_bx = min(b1[0], b2[0]), max(b1[0], b2[0])
    min_by, max_by = min(b1[1], b2[1]), max(b1[1], b2[1])
    if min_ax - max_bx > threshold or min_bx - max_ax > threshold:
        return True
    if min_ay - max_by > threshold or min_by - max_ay > threshold:
        return True
    return False

@njit(parallel=True)
def sum_of_min_segment_dists(st_coords, end_coords):
    n = len(st_coords)
    avg_dists = np.zeros(n)

    for i in prange(n):
        total_dist = 0.0
        count = 0
        for j in range(n):
            if i == j:
                continue
            if bounding_box_far(st_coords[i], end_coords[i], st_coords[j], end_coords[j]):
                continue
            total_dist += min(100, segment_to_segment_dist(st_coords[i], end_coords[i], st_coords[j], end_coords[j]))
            count += 1

        if count > 0:
            avg_dists[i] = total_dist / count
        else:
            avg_dists[i] = 100

    return np.sum(avg_dists)

@njit
def sum_of_min_segment_dists_with_one_coord(st_coords, end_coords, one):
    total_dist = 0.0
    count = 0

    target_st, target_end = st_coords[one], end_coords[one]

    for i in range(len(st_coords)):
        if i == one:
            continue
        if bounding_box_far(st_coords[i], end_coords[i], target_st, target_end):
            continue
        total_dist += min(100, segment_to_segment_dist(st_coords[i], end_coords[i], target_st, target_end))
        count += 1

    if count == 0:
        return 100 
    
    return total_dist / count

@njit(parallel=True)
def sum_of_dists(st_coords, end_coords):
    n = len(st_coords)
    total_length = 0.0
    
    # sqrt(2) - 1 값 대략 0.4142
    SQRT2_MINUS_ONE = np.sqrt(2) - 1

    for i in prange(n):
        # x, y 차이의 절대값 계산
        dx = abs(end_coords[i, 0] - st_coords[i, 0])
        dy = abs(end_coords[i, 1] - st_coords[i, 1])
        
        # 옥타일 거리 공식 적용
        dist = max(dx, dy) + (SQRT2_MINUS_ONE * min(dx, dy))
        total_length += dist
        
    return total_length

@njit
def sum_of_dists_with_one_coord(st_coords, end_coords, one):
    SQRT2_MINUS_ONE = np.sqrt(2) - 1

    dx = abs(end_coords[one, 0] - st_coords[one, 0])
    dy = abs(end_coords[one, 1] - st_coords[one, 1])

    return max(dx, dy) + (SQRT2_MINUS_ONE * min(dx, dy))

def octile_distance(x1, y1, x2, y2):
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)
    return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)