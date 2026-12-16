## Ground via 장애물 연동 (배치)
# 인스턴스 폴더에 ground_via.csv(add_ground_vias.py 출력)가 있을 때만 동작한다. 없으면 후보 via 목록을 그대로 돌려준다.
# 신호 via 후보 중 층 범위가 겹치는 ground via와 V_V(via-to-via) 미만으로 가까운 점을 후보에서 제외한다.
# 층 번호(benchmark 기준, m1=C4 층, m4=micro 층): via1 = {m3, m4}, via2 = {m2, m3}, via3 = {m1, m2}
import os
import numpy as np
import pandas as pd

from setting import V_V

NUM_LAYERS = 4
VIA_LAYERS = {1: (3, 4), 2: (2, 3), 3: (1, 2)}


def load_ground_vias(instance_dir):
    path = os.path.join(instance_dir, 'ground_via.csv')
    if not os.path.exists(path):
        return None
    gv = pd.read_csv(path)
    print(f"[ground via] {len(gv)} ground vias loaded from {path}")
    return gv


def filter_via_points(gv, via_level, points, x_gridline, y_gridline, nb_x_gridline):
    """points(격자 index 목록) 중 ground via와 충돌하는 점을 제외한 목록을 반환한다."""
    if gv is None or len(points) == 0:
        return points
    lo, hi = VIA_LAYERS[via_level]
    sel = gv[(gv['layer_from'] <= hi) & (gv['layer_to'] >= lo)]
    if len(sel) == 0:
        return points
    gv_xy = sel[['x', 'y']].to_numpy(dtype=float)
    pts = np.asarray(points)
    xs = np.asarray(x_gridline, dtype=float)[pts % nb_x_gridline]
    ys = np.asarray(y_gridline, dtype=float)[pts // nb_x_gridline]
    keep = np.ones(len(pts), dtype=bool)
    for gx, gy in gv_xy:
        keep &= (xs - gx) ** 2 + (ys - gy) ** 2 >= V_V ** 2
    out = [int(p) for p in pts[keep]]
    print(f"[ground via] via{via_level} candidates: {len(points)} -> {len(out)}")
    return out
