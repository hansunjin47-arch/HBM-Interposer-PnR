from functions import *
from functions_sub import *
from functions_improve import *
from functions_LAG import *
from functions_plotting import *

if __name__ == '__main__':
    START = time.time()
    xp.begin('preprocess (read input, build signals)')  # [revision] timer

    param_dict, version, origin_data, pkg_candidate_data, result_data, x_gridline, y_gridline, x_min, y_min, signals = preprocessing('./InputFiles/parameters.csv')
    print_dist(signals)

    ### Layer 1 ###
    xp.begin('L1-1a subgroup+masking')  # [revision] timer
    ## 1. Subgroup-based Re-routing with Random Ordering
    # Subgroup 생성 및 sorting
    result_data = make_subgroup(result_data, layer=1)
    # masking nodes
    layer1_masking_nodes = np.zeros((len(result_data), len(x_gridline), len(y_gridline)), dtype=np.int8)
    layer1_masking_nodes = layer1_masking(origin_data, result_data, x_min, y_min, layer1_masking_nodes)
    xp.begin('L1-1b initial routing (A*)')  # [revision] timer
    # routing
    st = time.time()
    result_data, signals = routing_layer(result_data, len(x_gridline), len(y_gridline), x_min, y_min, layer1_masking_nodes, signals, layer=1)
    print("time: {:.3f}".format(time.time() - st))
    # plotting
    plotting_layer_1(origin_data, result_data, signals, version)
    # save
    save_pkl(version, "1", signals, result_data)
    signals, result_data = read_pkl(version, "1")
    # Calculate Dist#####
    calculate_dist(signals, layer = 1, print=True)

    xp.begin('L1-2 LNS re-routing')  # [revision] timer
    ## 2. LNS with Re-routing
    im = improve(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=1)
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
    # plotting
    plotting_layer_1(origin_data, im.result_data, im.signals, version, '_after_LNS')
    result_data, signals = im.result_data, im.signals
    # save
    save_pkl(version, "2", signals, result_data)
    signals, result_data = read_pkl(version, "2")
    # Calculate Dist#####
    calculate_dist(signals, layer = 1, print=True)

    xp.begin('L1-3 LNS+LAG')  # [revision] timer
    ## 3. LNS with LAG
    lag = LAG(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=1)
    print("obj:", lag.obj)
    start = time.time()
    lag.run()
    end = time.time()
    print(f"걸린 시간: {end - start:.4f}초")
    print("obj after lag:", lag.obj)
    # plotting 
    plotting_layer_1(origin_data, lag.result_data, lag.signals, version, '_after_LAG')
    result_data, signals = lag.result_data, lag.signals
    # save
    save_pkl(version, "3", signals, result_data)
    signals, result_data = read_pkl(version, "3")

    # Calculate Dist
    calculate_dist(signals, layer = 1, print=True)

    xp.begin('L1-4 partial routing')  # [revision] timer
    ## 4. Partial Routing
    st = time.time()
    result_data, signals, PR_upper_layer, failed_signals1 = partial_routing(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=1)
    # plotting
    plotting_layer_1(origin_data, result_data, signals, version, '_after_partial_routing')
    
    for sig in signals.values():#####
        sx, sy = sig.via_coords[1]
        ex, ey = sig.via_coords[2]
        sig.dist[1] = (heuristic(sx, sy, ex, ey))/UNIT
    # Calculate Dist
    calculate_dist(signals, layer = 1)

    result_data, signals = partial_routing_with_failed(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, failed_signals1, failed_signals2=[], layer=1)
    print("time: {:.3f}".format(time.time() - st))

    for sig in signals.values():#####
        sx, sy = sig.via_coords[1]
        ex, ey = sig.via_coords[2]
        sig.dist[1] = (heuristic(sx, sy, ex, ey))/UNIT
    # Calculate Dist
    calculate_dist(signals, layer = 1, print=True)

    ### Layer 2 ###
    xp.begin('L2-1a subgroup+masking')  # [revision] timer
    ## 1. via1-via2 꼬임이 많은 subgroup 우선 라우팅
    # Subgroup 생성 및 sorting
    result_data = make_subgroup(result_data, layer=2)
    # masking nodes
    layer2_masking_nodes = np.zeros((len(result_data), len(x_gridline), len(y_gridline)), dtype=np.int8)
    layer2_masking_nodes = layer2_masking(result_data, x_min, y_min, layer2_masking_nodes)
    xp.begin('L2-1b initial routing (A*)')  # [revision] timer
    # routing
    st = time.time()
    result_data, signals = routing_layer(result_data, len(x_gridline), len(y_gridline), x_min, y_min, layer2_masking_nodes, signals, layer=2)
    print("time: {:.3f}".format(time.time() - st))
    # plotting
    plotting_layer_2(result_data, signals, version)
    # save
    save_pkl(version, "4", signals, result_data)
    signals, result_data = read_pkl(version, "4")
    # Calculate Dist#####
    calculate_dist(signals, layer = 2, print=True)

    xp.begin('L2-2 LNS re-routing')  # [revision] timer
    ## 2. LNS with Re-routing
    im = improve(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=2)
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
    # plotting
    plotting_layer_2(im.result_data, im.signals, version, '_after_LNS')
    result_data, signals = im.result_data, im.signals
    # save
    save_pkl(version, "5", signals, result_data)
    signals, result_data = read_pkl(version, "5")
    # Calculate Dist#####
    calculate_dist(signals, layer = 2, print=True)

    xp.begin('L2-3 LNS+LAG')  # [revision] timer
    ## 3. LNS with LAG
    lag = LAG(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=2)
    print("obj:", lag.obj)
    start = time.time()
    lag.run()
    end = time.time()
    print(f"걸린 시간: {end - start:.4f}초")
    print("obj after lag:", lag.obj)
    # plotting 
    plotting_layer_2(lag.result_data, lag.signals, version, '_after_LAG')
    result_data, signals = lag.result_data, lag.signals
    # save
    save_pkl(version, "6", signals, result_data)
    signals, result_data = read_pkl(version, "6")
    # Calculate Dist#####
    calculate_dist(signals, layer = 2, print=True)

    xp.begin('L2-4 partial routing')  # [revision] timer
    ## 4. Partial Routing
    result_data, signals, PR_upper_layer, failed_signals1 = partial_routing(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=2)
    # plotting
    plotting_layer_2(result_data, signals, version, '_after_partial_routing')

    for sig in PR_upper_layer:#####
        sx, sy = sig.via_coords[0]
        ex, ey = sig.via_coords[1]
        sig.dist[0] = (heuristic(sx, sy, ex, ey))/UNIT
    for sig in signals.values():#####
        sx, sy = sig.via_coords[2]
        ex, ey = sig.via_coords[3]
        sig.dist[2] = (heuristic(sx, sy, ex, ey))/UNIT
    # Calculate Dist
    calculate_dist(signals, layer = 2)
    
    xp.begin('L2-5 partial routing (adjacent layer)')  # [revision] timer
    ## 5. Partial Routing on Different Layer (upper layer)
    st = time.time()
    layer1_masking_nodes = np.zeros((len(PR_upper_layer), len(x_gridline), len(y_gridline)), dtype=np.int8)
    layer1_masking_nodes = layer1_masking_partial(origin_data, signals, x_min, y_min, layer1_masking_nodes, PR_upper_layer)
    result_data, signals, failed_signals2 = routing_layer_partial(result_data, len(x_gridline), len(y_gridline), x_min, y_min, layer1_masking_nodes, signals, PR_upper_layer, layer=1)
    # Calculate Dist
    calculate_dist(signals, layer = 1)

    result_data, signals = partial_routing_with_failed(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, failed_signals1, failed_signals2, layer=2)
    plotting_layer_1(origin_data, result_data, signals, version, '_after_partial_routing (upper layer)')
    print("time: {:.3f}".format(time.time() - st))

    for sig in signals.values():#####
        sx, sy = sig.via_coords[2]
        ex, ey = sig.via_coords[3]
        sig.dist[2] = (heuristic(sx, sy, ex, ey))/UNIT
    # Calculate Dist
    calculate_dist(signals, layer = 2, print=True)


    ### Layer 3 ###
    xp.begin('L3-1a subgroup+masking')  # [revision] timer
    ## 1. via2-via3 꼬임이 많은 subgroup 우선 라우팅
    # Subgroup 생성 및 sorting
    result_data = make_subgroup(result_data, layer=3)
    # masking nodes
    layer3_masking_nodes = np.zeros((len(result_data), len(x_gridline), len(y_gridline)), dtype=np.int8)
    layer3_masking_nodes = layer3_masking(result_data, x_min, y_min, layer3_masking_nodes)
    xp.begin('L3-1b initial routing (A*)')  # [revision] timer
    # routing
    st = time.time()
    result_data, signals = routing_layer(result_data, len(x_gridline), len(y_gridline), x_min, y_min, layer3_masking_nodes, signals, layer=3)
    print("time: {:.3f}".format(time.time() - st))
    # plotting
    plotting_layer_3(result_data, signals, version)
    # save
    save_pkl(version, "7", signals, result_data)
    signals, result_data = read_pkl(version, "7")
    # Calculate Dist#####
    calculate_dist(signals, layer = 3, print=True)

    xp.begin('L3-2 LNS re-routing')  # [revision] timer
    ## 2. LNS with Re-routing
    im = improve(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=3)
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
    # plotting
    plotting_layer_3(im.result_data, im.signals, version, '_after_LNS')
    result_data, signals = im.result_data, im.signals
    # save
    save_pkl(version, "8", signals, result_data)
    signals, result_data = read_pkl(version, "8")
    # Calculate Dist#####
    calculate_dist(signals, layer = 3, print=True)

    xp.begin('L3-3 LNS+LAG')  # [revision] timer
    ## 3. LNS with LAG
    lag = LAG(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=3)
    print("obj:", lag.obj)
    start = time.time()
    lag.run()
    end = time.time()
    print(f"걸린 시간: {end - start:.4f}초")
    print("obj after lag:", lag.obj)
    # plotting 
    plotting_layer_3(lag.result_data, lag.signals, version, '_after_LAG')
    result_data, signals = lag.result_data, lag.signals
    # save
    save_pkl(version, "9", signals, result_data)
    signals, result_data = read_pkl(version, "9")
    # Calculate Dist#####
    calculate_dist(signals, layer = 3, print=True)

    xp.begin('L3-4 partial routing')  # [revision] timer
    ## 4. Partial Routing
    st = time.time()
    result_data, signals, PR_upper_layer, failed_signals1 = partial_routing(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=3)
    # plotting
    plotting_layer_3(result_data, signals, version, '_after_partial_routing')

    for sig in PR_upper_layer:#####
        sx, sy = sig.via_coords[1]
        ex, ey = sig.via_coords[2]
        sig.dist[1] = (heuristic(sx, sy, ex, ey))/UNIT
    for sig in signals.values():#####
        sx, sy = sig.via_coords[3]
        ex, ey = sig.via_coords[4]
        sig.dist[3] = (heuristic(sx, sy, ex, ey))/UNIT
    # Calculate Dist
    calculate_dist(signals, layer = 3, print=True)
    
    xp.begin('L3-5 partial routing (adjacent layer)')  # [revision] timer
    ## 5. Partial Routing on Different Layer (upper layer)
    layer2_masking_nodes = np.zeros((len(PR_upper_layer), len(x_gridline), len(y_gridline)), dtype=np.int8)
    layer2_masking_nodes = layer2_masking_partial(signals, x_min, y_min, layer2_masking_nodes, PR_upper_layer)
    result_data, signals, failed_signals2 = routing_layer_partial(result_data, len(x_gridline), len(y_gridline), x_min, y_min, layer2_masking_nodes, signals, PR_upper_layer, layer=2)
    # Calculate Dist
    calculate_dist(signals, layer = 2)

    result_data, signals = partial_routing_with_failed(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, failed_signals1, failed_signals2, layer=3)
    plotting_layer_2(result_data, signals, version, '_after_partial_routing (upper layer)')
    print("time: {:.3f}".format(time.time() - st))

    for sig in signals.values():#####
        sx, sy = sig.via_coords[3]
        ex, ey = sig.via_coords[4]
        sig.dist[3] = (heuristic(sx, sy, ex, ey))/UNIT
    # Calculate Dist
    calculate_dist(signals, layer = 3, print=True)


    ### Layer 4 ###
    xp.begin('L4-1a subgroup+masking')  # [revision] timer
    ## 1. via3-pkg 꼬임이 많은 subgroup 우선 라우팅
    # Subgroup 생성 및 sorting
    result_data = make_subgroup(result_data, layer=4)
    # masking nodes
    layer4_masking_nodes = np.zeros((len(result_data), len(x_gridline), len(y_gridline)), dtype=np.int8)
    layer4_masking_nodes = layer4_masking(pkg_candidate_data, result_data, x_min, y_min, layer4_masking_nodes)
    xp.begin('L4-1b initial routing (A*)')  # [revision] timer
    # routing
    st = time.time()
    result_data, signals = routing_layer(result_data, len(x_gridline), len(y_gridline), x_min, y_min, layer4_masking_nodes, signals, layer=4)
    print("time: {:.3f}".format(time.time() - st))
    # plotting
    plotting_layer_4(pkg_candidate_data, result_data, signals, version)
    # save
    save_pkl(version, "10", signals, result_data)
    signals, result_data = read_pkl(version, "10")
    # Calculate Dist#####
    calculate_dist(signals, layer = 4, print=True)

    xp.begin('L4-2 LNS re-routing')  # [revision] timer
    ## 2. LNS with Re-routing
    im = improve(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=4)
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
    # plotting
    plotting_layer_4(pkg_candidate_data, im.result_data, im.signals, version, '_after_LNS')
    result_data, signals = im.result_data, im.signals
    # save
    save_pkl(version, "11", signals, result_data)
    signals, result_data = read_pkl(version, "11")
    # Calculate Dist#####
    calculate_dist(signals, layer = 4, print=True)

    xp.begin('L4-3 LNS+LAG')  # [revision] timer
    ## 3. LNS with LAG
    lag = LAG(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=4)
    print("obj:", lag.obj)
    start = time.time()
    lag.run()
    end = time.time()
    print(f"걸린 시간: {end - start:.4f}초")
    print("obj after lag:", lag.obj)
    # plotting 
    plotting_layer_4(pkg_candidate_data, lag.result_data, lag.signals, version, '_after_LAG')
    result_data, signals = lag.result_data, lag.signals
    # save
    save_pkl(version, "12", signals, result_data)
    signals, result_data = read_pkl(version, "12")
    # Calculate Dist#####
    calculate_dist(signals, layer = 4, print=True)

    xp.begin('L4-4 partial routing')  # [revision] timer
    ## 4. Partial Routing
    st = time.time()
    result_data, signals, PR_upper_layer, failed_signals1 = partial_routing(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, layer=4)
    # plotting
    plotting_layer_4(pkg_candidate_data, result_data, signals, version, '_after_partial_routing')

    for sig in PR_upper_layer:#####
        sx, sy = sig.via_coords[2]
        ex, ey = sig.via_coords[3]
        sig.dist[2] = (heuristic(sx, sy, ex, ey))/UNIT
    # Calculate Dist
    calculate_dist(signals, layer = 4)
    
    xp.begin('L4-5 partial routing (adjacent layer)')  # [revision] timer
    ## 5. Partial Routing on Different Layer (upper layer)
    layer3_masking_nodes = np.zeros((len(PR_upper_layer), len(x_gridline), len(y_gridline)), dtype=np.int8)
    layer3_masking_nodes = layer3_masking_partial(signals, x_min, y_min, layer3_masking_nodes, PR_upper_layer)
    result_data, signals, failed_signals2 = routing_layer_partial(result_data, len(x_gridline), len(y_gridline), x_min, y_min, layer3_masking_nodes, signals, PR_upper_layer, layer=3)
    # Calculate Dist
    calculate_dist(signals, layer = 3)

    result_data, signals = partial_routing_with_failed_last(pkg_candidate_data, origin_data, result_data, len(x_gridline), len(y_gridline), x_min, y_min, signals, failed_signals1, failed_signals2, layer=4)
    plotting_layer_3(result_data, signals, version, '_after_partial_routing (upper layer)')
    print("time: {:.3f}".format(time.time() - st))

    # Calculate Dist
    calculate_dist(signals, layer = 3)
    calculate_dist(signals, layer = 4, print=True)

    # save
    save_pkl(version, "13", signals, result_data)
    signals, result_data = read_pkl(version, "13")

    END = time.time()
    print(f"걸린 시간: {END - START:.4f}초")


    xp.begin('post-processing (turn/detour)')  # [revision] timer
    ### Turn & Detour 후처리
    start = time.time()

    N, M = len(x_gridline), len(y_gridline)
    G = np.full(N * M, INF, dtype=np.float64)
    previous = np.full(N * M, -1, dtype=np.int64)

    r = math.ceil(L_L)
    circle_template = L_L_circle_template

    for layer in range(4):
        for iter in range(3):
            print(layer, iter)
            masking_nodes = make_masking_nodes_last(origin_data, pkg_candidate_data, result_data, x_gridline, y_gridline, layer, x_min, y_min, signals)
            
            n, rows, cols = masking_nodes.shape
            for i, sig in enumerate(signals.values()):
                masking_nodes_for_i = masking_nodes[i]

                if len(sig.layer_routes[layer]) == 0:  # [revision] 연결 실패 신호는 후처리 생략
                    continue
                sx, sy = sig.layer_routes[layer][0]
                ex, ey = sig.layer_routes[layer][-1]
                sx, sy = int(sx - x_min) // UNIT, int(sy - y_min) // UNIT
                ex, ey = int(ex - x_min) // UNIT, int(ey - y_min) // UNIT

                start_idx = sx * M + sy
                end_idx = ex * M + ey
                start_dx, start_dy = 0, 0
                    
                G.fill(INF)
                previous.fill(-1)

                h = heuristic(sx, sy, ex, ey)
                f = H_COST * h
                G[start_idx] = 0
                queue = [(f, 0, 0, start_idx, sx, sy, start_dx, start_dy)] # f, g, dist, start_idx, start_x, start_y, start_dx, start_dy
                cri_dist = sig.dist[layer] + 50

                ## 시작지와 목적지 & Route Masking 해제
                for rx, ry in sig.layer_routes[layer]:
                    rx_idx, ry_idx = int((rx - x_min) // UNIT), int((ry - y_min) // UNIT)
                    masking_nodes[sig.i, rx_idx, ry_idx] = 0

                if layer == 0:
                    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, sx, sy, math.ceil(B_L))
                    target_area = masking_nodes[:, x1:x2, y1:y2]
                    sub_template = B_L_circle_template[tx1:tx2, ty1:ty2]
                    target_area[i][sub_template] = 0

                    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, ex, ey, math.ceil(V_L))
                    target_area = masking_nodes[:, x1:x2, y1:y2]
                    sub_template = V_L_circle_template[tx1:tx2, ty1:ty2]
                    target_area[i][sub_template] = 0
                elif layer == 3:
                    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, sx, sy, math.ceil(V_L))
                    target_area = masking_nodes[:, x1:x2, y1:y2]
                    sub_template = V_L_circle_template[tx1:tx2, ty1:ty2]
                    target_area[i][sub_template] = 0

                    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, ex, ey, math.ceil(P_L))
                    target_area = masking_nodes[:, x1:x2, y1:y2]
                    sub_template = P_L_circle_template[tx1:tx2, ty1:ty2]
                    target_area[i][sub_template] = 0
                else:
                    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, sx, sy, math.ceil(V_L))
                    target_area = masking_nodes[:, x1:x2, y1:y2]
                    sub_template = V_L_circle_template[tx1:tx2, ty1:ty2]
                    target_area[i][sub_template] = 0

                    x1, x2, y1, y2, tx1, tx2, ty1, ty2 = cal_xy_txy(rows, cols, ex, ey, math.ceil(V_L))
                    target_area = masking_nodes[:, x1:x2, y1:y2]
                    sub_template = V_L_circle_template[tx1:tx2, ty1:ty2]
                    target_area[i][sub_template] = 0

                min_h = h
                while queue:
                    f, g, d, u, ux, uy, p_dx, p_dy = heappop(queue)
                    if g > G[u]:
                        continue
                    if u == end_idx:
                        break

                    current_h = abs(ux - ex) + abs(uy - ey)
                    if current_h < min_h:
                        min_h = current_h
                            
                    directions_dist = AFTER[(p_dx, p_dy)]
                            
                    push_list = move_improve(directions_dist, g, d, p_dx, p_dy, u, ux, uy, ex, ey, N, M, masking_nodes_for_i, cri_dist, G, previous)
                    for p in push_list:
                        heappush(queue, p)

                if u != end_idx:
                    print(f"{layer, iter, i}")
                    print(f"  └ 남았던 최소 거리(Manhattan): {min_h}")
                    #print(sig.layer_routes[layer])
                    for x, y in sig.layer_routes[layer]:
                        ix, iy = int(x-x_min)//UNIT, int(y-y_min)//UNIT
                        if masking_nodes_for_i[ix, iy] != 0:
                            print(x, y, ix, iy)

                # 경로 복원 및 마스킹
                path = reconstruct_and_mask(end_idx, n, i, M, x_min, y_min, UNIT, previous, rows, cols, r, masking_nodes, circle_template)
                path.reverse()

                sig.layer_routes[layer] = path
    
    end = time.time()
    print(f"걸린 시간: {end - start:.4f}초")

    # save
    save_pkl(version, "14", signals, result_data)


    xp.begin('save final result')  # [revision] timer
    # Saving Result
    saving_result(signals, version)

    END = time.time()
    print(f"걸린 시간: {END - START:.4f}초")