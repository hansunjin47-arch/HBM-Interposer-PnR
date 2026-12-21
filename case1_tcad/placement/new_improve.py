from new_setting import *
from new_function import *
from new_function import make_patten_c, get_coord

import os as _os_toy  # [toy-viafix]
TOY_VIA_FIX = _os_toy.environ.get('HBM_TOY_VIA_FIX', '0') == '1'
TOY_MIN_SEG = [float(v) for v in _os_toy.environ.get('HBM_TOY_MIN_SEG', '20,12,12,28').split(',')]
TOY_GRID = float(_os_toy.environ.get('HBM_TOY_GRID', '4'))
_toy_cache = {}
def _toy_two_hop(a, b, ra, rb):
    """[toy-viafix] a -> m -> b 최단 octile 거리. m 은 TOY_GRID 격자점이고 |a-m| >= ra, |m-b| >= rb (유클리드).
    [case1] 긴 구간은 양 끝 주변 격자만 탐색 (전체 격자 탐색과 결과 동일, 검증함)."""
    key = (a, b, ra, rb)
    v = _toy_cache.get(key)
    if v is not None:
        return v
    import numpy as _np
    g = TOY_GRID
    span = abs(a[0] - b[0]) + abs(a[1] - b[1])
    if span <= 250:
        R = max(ra, rb) + span + 2 * g
        xs = _np.arange(_np.floor((min(a[0], b[0]) - R) / g), _np.ceil((max(a[0], b[0]) + R) / g) + 1) * g
        ys = _np.arange(_np.floor((min(a[1], b[1]) - R) / g), _np.ceil((max(a[1], b[1]) + R) / g) + 1) * g
        X, Y = _np.meshgrid(xs, ys); X, Y = X.ravel(), Y.ravel()
    else:
        XL, YL = [], []
        for c, r in ((a, ra), (b, rb)):
            h = r + 3 * g
            xs = _np.arange(_np.floor((c[0] - h) / g), _np.ceil((c[0] + h) / g) + 1) * g
            ys = _np.arange(_np.floor((c[1] - h) / g), _np.ceil((c[1] + h) / g) + 1) * g
            X_, Y_ = _np.meshgrid(xs, ys); XL.append(X_.ravel()); YL.append(Y_.ravel())
        X, Y = _np.concatenate(XL), _np.concatenate(YL)
    ok = (_np.hypot(X - a[0], Y - a[1]) >= ra - 1e-9) & (_np.hypot(X - b[0], Y - b[1]) >= rb - 1e-9)
    def oc(px, py, q):
        dx, dy = _np.abs(px - q[0]), _np.abs(py - q[1])
        return _np.maximum(dx, dy) + (_np.sqrt(2) - 1) * _np.minimum(dx, dy)
    v = float((oc(X, Y, a) + oc(X, Y, b))[ok].min())
    _toy_cache[key] = v
    return v

_toy_d2_cache = {}
def _toy_d2_nearest(b, pkx, pky):
    """[case1] via2 b -> via3 -> 가장 가까운 PKG 후보 최단 거리. two_hop <= octile + 2(rc+rd) 이므로 그 범위 안 후보만 정확히 계산."""
    v = _toy_d2_cache.get(b)
    if v is not None:
        return v
    import numpy as _np
    dx, dy = _np.abs(pkx - b[0]), _np.abs(pky - b[1])
    oc = _np.maximum(dx, dy) + (_np.sqrt(2) - 1) * _np.minimum(dx, dy)
    lim = oc.min() + 2 * (TOY_MIN_SEG[2] + TOY_MIN_SEG[3])
    idx = _np.nonzero(oc <= lim)[0]
    v = min(_toy_two_hop(b, (float(pkx[k]), float(pky[k])), TOY_MIN_SEG[2], TOY_MIN_SEG[3]) for k in idx)
    _toy_d2_cache[b] = v
    return v

class Result:
    def __init__(self, matchs, st_x_array, st_y_array, end_x_array, end_y_array, available_point, eligibility_dict, max_iter, parameter, a=1):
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
        self.groups = np.array([m.group for m in matchs], dtype=np.int64)

        self.num_matchs = len(matchs)
        self.st_x_array = st_x_array
        self.st_y_array = st_y_array
        self.end_x_array = end_x_array
        self.end_y_array = end_y_array
        self.available_point = available_point
        self.available_match_point = self.compute_available_match_point(matchs)
        self.end_to_available_point = {p: i for i, p in enumerate(available_point)}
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
        self.a3 = parameter.a3 * a
        self.a4 = parameter.a4
        import os as _os
        self.a5 = float(_os.environ.get('HBM_VIA_DIST_W', '0')) * a  # [toy] 전체 거리 가중치
        
        # pkg 관련
        available_pkg_point = make_patten_c(parameter.nb_x_gridline, parameter.nb_y_gridline)
        self.available_pkg_point = sorted(available_pkg_point)
        pkg_x_array, pkg_y_array = zip(*[get_coord(point, len(self.x_gridline)) for point in self.available_pkg_point])
        self.pkg_x_array = np.array([self.x_gridline[x] for x in pkg_x_array])
        self.pkg_y_array = np.array([self.y_gridline[y] for y in pkg_y_array])
        p = parameter
        dist_arr = np.array([[0, 0], [p.g1_max/(p.skew_ratio_g1+p.beta1), p.g1_max], [p.g2_max/(p.skew_ratio_g2+p.beta1), p.g2_max], 
                             [p.g3_max/(p.skew_ratio_g3+p.beta1), p.g3_max], [p.g4_max/(p.skew_ratio_g4+p.beta1), p.g4_max], [p.g5_max/(p.skew_ratio_g5+p.beta1), p.g5_max]], dtype=np.float64)
        self.g_range = dist_arr[self.groups]

        # obj
        self.obj = self.cal_obj(matchs)

    def _via_total_dist(self, end_coords, i=None):  # [toy] TSV->via2 + via2->가장 가까운 PKG (octile)
        if self.a5 == 0:
            return 0.0
        st = self.st_coords if i is None else self.st_coords[i:i + 1]
        en = np.asarray(end_coords, dtype=np.float64) if i is None else np.asarray(end_coords, dtype=np.float64)[i:i + 1]
        if TOY_VIA_FIX:  # [toy-viafix] via1 / via3 를 거쳐 가는 최단 octile 거리 (간격 규칙 만족하는 격자점만)
            tot = 0.0  # [case1] 캐시 사용 (값은 toy 수정과 같음)
            for a_, b_ in zip(st, en):
                a_t, b_t = (float(a_[0]), float(a_[1])), (float(b_[0]), float(b_[1]))
                tot += _toy_two_hop(a_t, b_t, TOY_MIN_SEG[0], TOY_MIN_SEG[1]) + _toy_d2_nearest(b_t, self.pkg_x_array, self.pkg_y_array)
            return float(tot)
        dx, dy = np.abs(st[:, 0] - en[:, 0]), np.abs(st[:, 1] - en[:, 1])
        d1 = np.maximum(dx, dy) + OCT_CONST * np.minimum(dx, dy)
        px, py = np.abs(en[:, 0:1] - self.pkg_x_array[None, :]), np.abs(en[:, 1:2] - self.pkg_y_array[None, :])
        d2m = np.maximum(px, py) + OCT_CONST * np.minimum(px, py)
        d2 = d2m.min(axis=1)
        return float((d1 + d2).sum())

    def cal_obj(self, matchs):
        #partitions = self.partitions
        neigh_matrix = self.neigh_matrix
        st_coords = self.st_coords
        end_coords = np.array([m.end_coor for m in matchs])
        obj1 = count_crossings(st_coords, end_coords)
        obj2 = count_direction_conflict(neigh_matrix, st_coords, end_coords)
        #obj2 = count_direction_conflict(partitions, st_coords, end_coords)
        if self.a3 != 0:
            obj3 = self.cal_obj3_sub(end_coords)
        else:
            obj3 = 0
        obj4 = sum_of_min_segment_dists(st_coords, end_coords)
        return self.a1 * obj1 + self.a2*obj2 + self.a3*obj3 + self.a4*obj4 + self.a5*self._via_total_dist(end_coords)
    
    def cal_obj_with_new_end_coords(self, end_coords, matchs):
        #partitions = self.partitions
        neigh_matrix = self.neigh_matrix
        st_coords = self.st_coords
        obj1 = count_crossings(st_coords, end_coords)
        obj2 = count_direction_conflict(neigh_matrix, st_coords, end_coords)
        #obj2 = count_direction_conflict(partitions, st_coords, end_coords)
        if self.a3 != 0:
            obj3 = self.cal_obj3_sub(end_coords)
        else:
            obj3 = 0
        obj4 = sum_of_min_segment_dists(st_coords, end_coords)
        return self.a1 * obj1 + self.a2*obj2 + self.a3*obj3 + self.a4*obj4 + self.a5*self._via_total_dist(end_coords)

    def cal_obj_with_one_coord(self, end_coords, i, penalty_matrix, sorted_idx):
        #partitions = self.partitions
        target_neigh_matrix = self.neigh_matrix[i]
        st_coords = self.st_coords
        obj1 = count_crossings_with_one_coord(st_coords, end_coords, i)
        obj2 = count_direction_conflict_with_one_coord(target_neigh_matrix, st_coords, end_coords, i)
        #obj2 = count_direction_conflict_with_one_coord(partitions, st_coords, end_coords, i)
        if self.a3 != 0:
            obj3, pm, si = self.cal_obj3_sub_greedy(end_coords, i, penalty_matrix, sorted_idx)
        else:
            obj3, pm, si = 0, 0, 0
        obj4 = sum_of_min_segment_dists_with_one_coord(st_coords, end_coords, i)
        return self.a1 * obj1 + self.a2*obj2 + self.a3*obj3 + self.a4*obj4 + self.a5*self._via_total_dist(end_coords, i), pm, si
    
    def cal_obj1(self, matchs):
        st_coords = self.st_coords
        end_coords = np.array([m.end_coor for m in matchs])
        return count_crossings(st_coords, end_coords)
    
    def cal_obj2(self, matchs):
        #partitions = self.partitions
        neigh_matrix = self.neigh_matrix
        st_coords = self.st_coords
        end_coords = np.array([m.end_coor for m in matchs])
        return count_direction_conflict(neigh_matrix, st_coords, end_coords)
        #return count_direction_conflict(partitions, st_coords, end_coords)
    
    def cal_obj3(self, matchs):
        end_coords = np.array([m.end_coor for m in matchs], dtype=np.float64)

        penalty_matrix = compute_penalty_matrix_numba(end_coords, self.st_coords, self.pkg_x_array, self.pkg_y_array, self.g_range)
        valid_cols = np.where(np.any(penalty_matrix < 1e8, axis=0))[0]
        sub_pm = penalty_matrix[:, valid_cols]

        row_ind, col_ind = linear_sum_assignment(sub_pm)

        return np.sum(sub_pm[row_ind, col_ind] < 1e8)
    
    def cal_obj3_sub(self, end_coords):
        penalty_matrix = compute_penalty_matrix_numba(end_coords, self.st_coords, self.pkg_x_array, self.pkg_y_array, self.g_range)
        valid_cols = np.where(np.any(penalty_matrix < 1e8, axis=0))[0]
        sub_pm = penalty_matrix[:, valid_cols]

        row_ind, col_ind = linear_sum_assignment(sub_pm)

        return np.sum(sub_pm[row_ind, col_ind] < 1e8)
    
    def cal_obj3_sub_greedy(self, end_coords, i, penalty_matrix, sorted_idx):
        penalty_matrix = compute_penalty_matrix_for_i(end_coords, self.st_coords, self.pkg_x_array, self.pkg_y_array, self.g_range, i, penalty_matrix)
        search_limit = min(50, penalty_matrix.shape[1])
        idx = np.argpartition(penalty_matrix[i], search_limit - 1)
        sorted_idx[i, :search_limit] = idx[:search_limit][np.argsort(penalty_matrix[i, idx[:search_limit]])]
        
        col_ind = greedy_assignment(sorted_idx, search_limit)

        return np.sum(col_ind != -1), penalty_matrix, sorted_idx
    
    def cal_obj4(self, matchs):
        st_coords = self.st_coords
        end_coords = np.array([m.end_coor for m in matchs])
        return sum_of_min_segment_dists(st_coords, end_coords)
    
    def compute_available_match_point(self, matchs):
        available_match_point = self.available_point[:]
        for match in matchs:
            try:
                available_match_point.remove(match.end)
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
            if r < 0.25:
                destroy_indices = self.destroy2(cur_matchs)
            elif r < 0.5:
                destroy_indices = self.destroy3(cur_matchs, destroy_num1, destroy_dist1)
            elif r < 0.75:
                destroy_indices = self.destroy3(cur_matchs, destroy_num2, destroy_dist2)
            else:
                destroy_indices = self.destroy5(cur_matchs)
            if len(destroy_indices) == 0:
                continue

            for i in destroy_indices:
                cur_matchs[i] = best_matchs[i].copy() # destroy할 조합만 copy
                cur_available_match_point.append(cur_matchs[i].end)

            cur_matchs, cur_obj, cur_available_match_point = self.repair3(cur_matchs, cur_available_match_point, destroy_indices)

            xp.lns_iter(t, cur_obj, best_obj)  # [revision]
            if cur_obj < best_obj:
                if t - last_print_iter >= print_iter:  # print_iter회 이상 차이날 때만 출력
                    print(f"Iter {t}: Improved from {best_obj:.2f} to {cur_obj:.2f}")
                    last_print_iter = t
                best_obj, best_matchs, best_available_match_point = cur_obj, cur_matchs, cur_available_match_point
                no_improve = 0
            else:
                no_improve += 1
                if no_improve == stop_iter:
                    print("early stop!")
                    break

        xp.lns_end(locals().get('t'), no_improve, self.max_iter, stop_iter, best_obj)  # [revision]

        self.obj = best_obj
        self.matchs = best_matchs
        self.available_match_point = best_available_match_point
        return best_obj, best_matchs, best_available_match_point

    def destroy1(self): # 완전 무작위
        destroy_indices = random.sample(range(self.num_matchs), int(self.num_matchs * self.destroy_ratio))
        return destroy_indices
    
    def destroy2(self, matchs): # 꼬임 관계에 있는 match들
        st_coords = self.st_coords
        end_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            end_coords[i][0], end_coords[i][1] = m.end_coor

        while True:
            selected_idx = random.randint(0, self.num_matchs - 1)
            destroy_indices = find_crossing_indices(st_coords, end_coords, selected_idx)
            if destroy_indices:
                return destroy_indices
    
    def destroy3(self, matchs, extra_k, dist_thresh): # 꼬임 관계에 있는 match들 + 근처 extra_k개 match들
        st_coords = self.st_coords
        end_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            end_coords[i][0], end_coords[i][1] = m.end_coor

        while True:
            s = random.randint(0, self.num_matchs - 1)
            destroy = set(find_crossing_indices(st_coords, end_coords, s))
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
        
    def destroy4(self, matchs): # 상하좌우가 유지 안되는 match들
        st_coords = self.st_coords
        end_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            end_coords[i][0], end_coords[i][1] = m.end_coor
        
        while True:
            s = random.randint(0, self.num_matchs - 1)
            destroy = find_direction_conflict_indices(st_coords, end_coords, s)
            if destroy:
                return destroy
            
    def destroy5(self, matchs): # 꼬임관계 + 상하좌우 유지 안됨
        st_coords = self.st_coords
        end_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            end_coords[i][0], end_coords[i][1] = m.end_coor
        partitions = self.partitions
        
        while True:
            s = random.randint(0, self.num_matchs - 1)

            crossing = find_crossing_indices(st_coords, end_coords, s)
            if crossing:
                direction = find_direction_conflict_indices(partitions, st_coords, end_coords, s)
                destroy_indices = list(set(crossing) | set(direction))
                return destroy_indices
            
    def destroy6(self, matchs, extra_k, dist_thresh): # 길이 유지 안되는 match + 근처 extra_k개 match들
        st_coords = self.st_coords
        elig = self.eligibility_dict
        destroy_candi = [i for i in range(len(matchs)) if matchs[i].end not in elig[matchs[i].st]]
        destroy = []

        if destroy_candi:
            s = random.choice(destroy_candi)
            dists = np.linalg.norm(st_coords - matchs[s].st_coor, axis=1)
            neighbors = np.argsort(dists)
            for i in neighbors:
                if i != s and dists[i] < dist_thresh:
                    destroy.append(i)
                    if len(destroy) >= 1 + extra_k:
                        break
            return destroy
        else:
            return []
        
    def destroy7(self, matchs, extra_k, dist_thresh): # random match + 근처 extra_k개 match들
        st_coords = self.st_coords
        end_coords = np.empty((self.num_matchs, 2), dtype=np.float32)
        for i, m in enumerate(matchs):
            end_coords[i][0], end_coords[i][1] = m.end_coor

        while True:
            s = random.randint(0, self.num_matchs - 1)
            destroy = {s}
            len_d = len(destroy)

            dists = np.linalg.norm(st_coords - st_coords[s], axis=1)
            neighbors = np.argsort(dists)
            for i in neighbors:
                if i not in destroy and dists[i] < dist_thresh:
                    destroy.add(i)
                    if len(destroy) >= len_d + extra_k:
                        break
            return list(destroy)
        
    def repair1(self, matchs, available_match_point, destroy_indices): # 완전 무작위
        available_match_point = set(available_match_point)

        for i in destroy_indices:
            eligible_points = self.eligibility_dict[matchs[i].st]
            points = list(available_match_point.intersection(eligible_points))
            if points:
                selected_point = random.choice(points)
            else:
                return matchs, 999999, available_match_point
            available_match_point.remove(selected_point)
            selected_point_idx = self.end_to_available_point[selected_point]
            matchs[i].end, matchs[i].end_coor = selected_point, (self.end_x_array[selected_point_idx], self.end_y_array[selected_point_idx])

        obj = self.cal_obj(matchs)
        return matchs, obj, list(available_match_point)
    
    def repair2(self, matchs, available_match_point, destroy_indices): # greedy
        available_match_point = set(available_match_point)

        end_coords = np.array([m.end_coor for m in matchs])

        end_x, end_y = self.end_x_array, self.end_y_array

        for i in destroy_indices:
            eligible_points = self.eligibility_dict[matchs[i].st]
            points = list(available_match_point.intersection(eligible_points))
            if points:
                min_obj = 1e9
                selected_point = -1

                for p in points:
                    idx = self.end_to_available_point[p]
                    end_coords[i] = (end_x[idx], end_y[idx])

                    obj = self.cal_obj_with_new_end_coords(end_coords, matchs)
                    if obj < min_obj:
                        min_obj = obj
                        selected_point = p
            else:
                return matchs, 999999, available_match_point
            available_match_point.remove(selected_point)
            selected_point_idx = self.end_to_available_point[selected_point]
            matchs[i].end, matchs[i].end_coor = selected_point, (end_x[selected_point_idx], end_y[selected_point_idx])
            end_coords[i] = matchs[i].end_coor

        obj = self.cal_obj_with_new_end_coords(end_coords, matchs)
        return matchs, obj, list(available_match_point)

    def repair3(self, matchs, available_match_point, destroy_indices): # greedy random sequential
        num_trials = self.greedy_repeat_run

        end_x, end_y = self.end_x_array, self.end_y_array
        best_obj = float('inf')
        best_matchs = None
        best_available = None

        # 원본 coords, matchs 보존
        base_end_coords = np.array([m.end_coor for m in matchs])
        base_penalty_matrix = compute_penalty_matrix_numba(base_end_coords, self.st_coords, self.pkg_x_array, self.pkg_y_array, self.g_range)
        base_sorted_idx = np.argsort(base_penalty_matrix, axis=1).astype(np.int16)

        for _ in range(num_trials):
            # 1) 상태 복사
            cur_matchs = matchs[:]
            for i in destroy_indices:
                cur_matchs[i] = matchs[i].copy() # destroy할 조합만 copy
            cur_available = set(available_match_point)
            end_coords = base_end_coords.copy()
            penalty_matrix = base_penalty_matrix.copy()
            sorted_idx = base_sorted_idx.copy()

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
                min_obj, sel_p, cal_pm, cal_si = float('inf'), None, None, None
                for p in points:
                    idx = self.end_to_available_point[p]
                    end_coords[i] = (end_x[idx], end_y[idx])
                    obj, pm, si = self.cal_obj_with_one_coord(end_coords, i, penalty_matrix, sorted_idx)
                    if obj < min_obj:
                        min_obj, sel_p, cal_pm, cal_si = obj, p, pm, si
                        
                # 반영
                cur_available.remove(sel_p)
                sel_idx = self.end_to_available_point[sel_p]
                cur_matchs[i].end = sel_p
                cur_matchs[i].end_coor = (end_x[sel_idx], end_y[sel_idx])
                end_coords[i] = cur_matchs[i].end_coor
                penalty_matrix = cal_pm
                sorted_idx = cal_si
            else:
                # 모든 i 처리 성공 시 최종 Obj 계산
                obj = self.cal_obj_with_new_end_coords(end_coords, cur_matchs)
                if obj < best_obj:
                    best_obj = obj
                    best_matchs = cur_matchs
                    best_available = cur_available

        # 실패한 경우 원본 그대로 반환
        if best_matchs is None:
            return matchs, 999999, available_match_point
        return best_matchs, best_obj, list(best_available)

class Match:
    __slots__ = ['st', 'end', 'group', 'partition', 'st_coor', 'end_coor', 'net_name']

    def __init__(self, st, end, group, partition, st_coor, end_coor, net_name):
        self.st = st
        self.end = end
        self.group = group
        self.partition = partition
        self.st_coor = st_coor
        self.end_coor = end_coor
        self.net_name = net_name
    
    def copy(self):
        return Match(self.st, self.end, self.group, self.partition, self.st_coor, self.end_coor, self.net_name)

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

def octile_distance(x1, y1, x2, y2):
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)
    return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)

@njit
def compute_penalty_matrix_numba(end_coords, st_coords, pkg_x_array, pkg_y_array, g_range):
    num_signals = end_coords.shape[0]
    num_pkgs = pkg_x_array.shape[0]

    penalty_matrix = np.empty((num_signals, num_pkgs), dtype=np.float64)
    
    base_via_dist = np.empty(num_signals, dtype=np.float64)
    for i in range(num_signals):
        dx_b = abs(st_coords[i, 0] - end_coords[i, 0])
        dy_b = abs(st_coords[i, 1] - end_coords[i, 1])
        base_via_dist[i] = max(dx_b, dy_b) + OCT_CONST * min(dx_b, dy_b)

    for i in range(num_signals):
        b_dist = base_via_dist[i]
        g_min = g_range[i, 0]
        g_max = g_range[i, 1]
        
        for j in range(num_pkgs):
            dx = abs(end_coords[i, 0] - pkg_x_array[j])
            dy = abs(end_coords[i, 1] - pkg_y_array[j])
            od_val = max(dx, dy) + OCT_CONST * min(dx, dy)

            total_dist = b_dist + od_val
            if g_min <= total_dist <= g_max:
                penalty_matrix[i, j] = od_val
            else:
                penalty_matrix[i, j] = 1e9 # 적당히 큰 패널티 값
                
    return penalty_matrix

@njit
def compute_penalty_matrix_for_i(end_coords, st_coords, pkg_x_array, pkg_y_array, g_range, i, penalty_matrix):
    ex, ey = end_coords[i, 0], end_coords[i, 1]
    sx, sy = st_coords[i, 0], st_coords[i, 1]

    dx_b = abs(sx - ex)
    dy_b = abs(sy - ey)
    b_dist = max(dx_b, dy_b) + OCT_CONST * min(dx_b, dy_b)
    
    g_min = g_range[i, 0]
    g_max = g_range[i, 1]

    dxs = np.abs(ex - pkg_x_array)
    dys = np.abs(ey - pkg_y_array)
 
    od_vals = np.maximum(dxs, dys) + OCT_CONST * np.minimum(dxs, dys)
    total_dists = b_dist + od_vals

    mask = (total_dists >= g_min) & (total_dists <= g_max)
    penalty_matrix[i, :] = np.where(mask, od_vals, 1e9)
    
    return penalty_matrix

@njit(fastmath=True)
def greedy_assignment(sorted_idx_matrix, search_limit):
    num_signals, num_pkgs = sorted_idx_matrix.shape
    col_ind = np.full(num_signals, -1, dtype=np.int64)
    used_pkg = np.zeros(num_pkgs, dtype=np.bool_)

    for i in range(num_signals):
        # 정렬된 인덱스를 따라가며 가장 먼저 발견되는 used_pkg == False를 선택
        # 이미 정렬되어 있으므로 처음 발견되는 것이 무조건 최솟값임
        for j in range(search_limit):
            target_pkg = sorted_idx_matrix[i, j]
            
            if not used_pkg[target_pkg]:
                col_ind[i] = target_pkg
                used_pkg[target_pkg] = True
                break # 최솟값을 찾았으므로 즉시 종료 (Early Exit)
                
    return col_ind