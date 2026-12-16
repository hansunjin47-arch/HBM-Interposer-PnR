from functions import *
from setting import *

class signal:
    def __init__(self, idx, i, row, max_group_lengths, min_group_lengths):
        self.idx = idx # result_data에서 index
        self.i = i # dict에서 순서
        self.netname = row['netname']
        self.group = row['group']
        self.base_x = row['tsv_x']
        self.base_y = row['tsv_y']
        self.cri_dist1 = max_group_lengths[self.group]*SIGMA_MULTIPLIER[self.group]/UNIT # 1+sigma_gN (yaml 연계)
        self.cri_dist2 = min_group_lengths[self.group]/UNIT #0.95
    
        dist = np.zeros(4)

        dx = abs(row["via1_x"] - row["tsv_x"])
        dy = abs(row["via1_y"] - row["tsv_y"])
        dist[0] = (max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy))/UNIT # L1

        dx = abs(row["via2_x"] - row["via1_x"])
        dy = abs(row["via2_y"] - row["via1_y"])
        dist[1] = (max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy))/UNIT # L2

        dx = abs(row["via3_x"] - row["via2_x"])
        dy = abs(row["via3_y"] - row["via2_y"])
        dist[2] = (max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy))/UNIT # L3

        dx = abs(row["bump_x_post"] - row["via3_x"])
        dy = abs(row["bump_y_post"] - row["via3_y"])
        dist[3] = (max(dx, dy) + (np.sqrt(2) - 1) * min(dx, dy))/UNIT # L4

        self.dist = dist # placement 거리 or routing 거리

        self.layer_routes = [[], [], [], []] # L1, L2, L3, L4
        self.via_coords = [[row["tsv_x"], row["tsv_y"]], [row["via1_x"], row["via1_y"]], [row["via2_x"], row["via2_y"]], 
                           [row["via3_x"], row["via3_y"]], [row["bump_x_post"], row["bump_y_post"]]] # BASE, Via1, Via2, Via3, PKG

class node:
    def __init__(self, ctrs):
        self.ctrs = ctrs
        self.lb = None
        self.dual = None
        self.sol = None

    def __lt__(self, other):
        return self.lb < other.lb