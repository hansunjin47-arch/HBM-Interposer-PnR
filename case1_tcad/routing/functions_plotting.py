from setting import *

def diameter_to_s(diameter):
        radius = diameter / 2
        return radius**2 / 100

def plotting_layer_1(origin_data, result_data, signals, ver, ment = ''):
    if xp.NO_PLOT: return  # [revision]
    plt.figure(figsize=(20, 20)) 
    
    plt.scatter(origin_data['tsv_x'], origin_data['tsv_y'], s=diameter_to_s(25), c='lightpink') # dummy bump
    plt.scatter(result_data['tsv_x'], result_data['tsv_y'], s=diameter_to_s(25), c='purple') # base bump
    plt.scatter(result_data['via1_x'], result_data['via1_y'], s=diameter_to_s(20), c='navy') # via1
    # Layer 1 route
    for idx, sig in signals.items():
        route = getattr(sig, 'layer_routes', None)[0]
        arr = np.asarray(route, dtype=float)  # shape (L, 2)
        row = result_data.loc[idx]
        tsv_x, tsv_y, via1_x, via1_y = row['tsv_x'], row['tsv_y'], row['via1_x'], row['via1_y']
        if len(route) < 1:
            # routing 실패 빨간색으로 표시
            plt.plot([tsv_x, via1_x], [tsv_y, via1_y], c='red', linewidth=0.25, linestyle='--') 
        else:
            plt.plot(arr[:, 0], arr[:, 1], linewidth=0.5, c='navy')
    
    plt.savefig(f"./Plotting/Layer1{ment}_ver{ver}.png", dpi=300, bbox_inches='tight')
    plt.close()

def plotting_layer_2(result_data, signals, ver, title=''):
    if xp.NO_PLOT: return  # [revision]
    plt.figure(figsize=(20, 20)) 

    plt.scatter(result_data['via1_x'], result_data['via1_y'], s=diameter_to_s(20), c='navy') # via1
    plt.scatter(result_data['via2_x'], result_data['via2_y'], s=diameter_to_s(20), c='orange') # via2
    
    # Layer 2 route
    for idx, sig in signals.items():
        route = getattr(sig, f'layer_routes', None)[1]
        arr = np.asarray(route, dtype=float)  # shape (L, 2)
        row = result_data.loc[idx]
        via1_x, via1_y, via2_x, via2_y = row['via1_x'], row['via1_y'], row['via2_x'], row['via2_y']
        if len(route) < 1:
            # routing 실패 빨간색으로 표시
            plt.plot([via1_x, via2_x], [via1_y, via2_y], c='red', linewidth=0.25, linestyle='--') 
        else:
            plt.plot(arr[:, 0], arr[:, 1], linewidth=0.5, c='orange')

    plt.savefig(f"./Plotting/Layer2{title}_ver{ver}.png", dpi=300, bbox_inches='tight')
    plt.close()

def plotting_layer_3(result_data, signals, ver, title=''):
    if xp.NO_PLOT: return  # [revision]
    plt.figure(figsize=(20, 20)) 

    plt.scatter(result_data['via2_x'], result_data['via2_y'], s=diameter_to_s(20), c='navy') # via2
    plt.scatter(result_data['via3_x'], result_data['via3_y'], s=diameter_to_s(20), c='orange') # via3
    
    # Layer 3 route
    for idx, sig in signals.items():
        route = getattr(sig, f'layer_routes', None)[2]
        arr = np.asarray(route, dtype=float)  # shape (L, 2)
        row = result_data.loc[idx]
        via2_x, via2_y, via3_x, via3_y = row['via2_x'], row['via2_y'], row['via3_x'], row['via3_y']
        if len(route) < 1:
            # routing 실패 빨간색으로 표시
            plt.plot([via2_x, via3_x], [via2_y, via3_y], c='red', linewidth=0.25, linestyle='--') 
        else:
            plt.plot(arr[:, 0], arr[:, 1], linewidth=0.5, c='green')

    plt.savefig(f"./Plotting/Layer3{title}_ver{ver}.png", dpi=300, bbox_inches='tight')
    plt.close()

def plotting_layer_4(pkg_candidate_data, result_data, signals, ver, ment = ''):
    if xp.NO_PLOT: return  # [revision]
    plt.figure(figsize=(20, 20)) 
    
    plt.scatter(pkg_candidate_data['bump_x'], pkg_candidate_data['bump_y'], s=diameter_to_s(50), c='lightpink') # dummy bump
    plt.scatter(result_data['via3_x'], result_data['via3_y'], s=diameter_to_s(20), c='navy') # via3
    plt.scatter(result_data['bump_x_post'], result_data['bump_y_post'], s=diameter_to_s(50), c='orange') # pkg
    # Layer 4 route
    for idx, sig in signals.items():
        route = getattr(sig, f'layer_routes', None)[3]
        arr = np.asarray(route, dtype=float)  # shape (L, 2)
        row = result_data.loc[idx]
        via3_x, via3_y, pkg_x, pkg_y = row['via3_x'], row['via3_y'], row['bump_x_post'], row['bump_y_post']
        if len(route) < 1:
            # routing 실패 빨간색으로 표시
            plt.plot([via3_x, pkg_x], [via3_y, pkg_y], c='red', linewidth=0.25, linestyle='--') 
        else:
            plt.plot(arr[:, 0], arr[:, 1], linewidth=0.5, c='darkred')

    plt.savefig(f"./Plotting/Layer4{ment}_ver{ver}.png", dpi=300, bbox_inches='tight')
    plt.close()