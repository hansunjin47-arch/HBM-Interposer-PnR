## Ground via 장애물 연동 (라우팅)
# 인스턴스 폴더에 ground_via.csv(add_ground_vias.py 출력)가 있을 때만 동작한다. 없으면 install()은 아무것도 하지 않는다.
# 기존 masking 함수들의 결과 위에 ground via 주변 node를 -1로 덧씌우는 방식이라 탐색 로직은 바뀌지 않는다.
#   - 배선 masking: ground via 중심에서 V_L(via-to-line) 이내 node 차단
#   - via 배치 masking(masking_node_for_via): V_V(via-to-via) 이내 node 차단
# 층 번호: ground_via.csv는 benchmark 기준(m1=C4 층, mL=micro 층), 라우팅 코드는 layer 1=micro 층, layer 4=C4 층.
import functools
import inspect
import sys

from setting import *

NUM_LAYERS = 4
PAD = 64  # window가 layout 밖으로 PADDING만큼 나가는 경우를 위한 여유 node 수

_state = {}


def _ground_via_path():
    return f'../../benchmark datasets/data/{DIFFICULTY}/{INSTANCE_NAME}/ground_via.csv'


def _stamp(grid, gx, gy, template):
    r = template.shape[0] // 2
    grid[gx - r + PAD:gx + r + 1 + PAD, gy - r + PAD:gy + r + 1 + PAD] |= template


def _build(gv, x0, y0, nx, ny):
    # layer(라우팅 번호)별 정적 차단 grid: 배선용(V_L), via 배치용(V_V)
    wire = {k: np.zeros((nx + 2 * PAD, ny + 2 * PAD), dtype=bool) for k in range(1, NUM_LAYERS + 1)}
    via = {k: np.zeros((nx + 2 * PAD, ny + 2 * PAD), dtype=bool) for k in range(1, NUM_LAYERS + 1)}
    for row in gv.itertuples():
        gx, gy = int(round((row.x - x0) / UNIT)), int(round((row.y - y0) / UNIT))
        for m in range(int(row.layer_from), int(row.layer_to) + 1):
            k = NUM_LAYERS + 1 - m
            _stamp(wire[k], gx, gy, V_L_circle_template)
            _stamp(via[k], gx, gy, V_V_circle_template)
    return wire, via


def _apply(mask, layers, x_min, y_min, kind):
    grids = _state['via' if kind == 'via' else 'wire']
    rows, cols = mask.shape[-2], mask.shape[-1]
    ox, oy = (x_min - _state['x0']) / UNIT, (y_min - _state['y0']) / UNIT
    if abs(ox - round(ox)) > 1e-6 or abs(oy - round(oy)) > 1e-6:
        raise RuntimeError(f"[ground via] window origin not on the routing grid: x_min={x_min}, y_min={y_min}")
    ox, oy = int(round(ox)) + PAD, int(round(oy)) + PAD
    block = np.zeros((rows, cols), dtype=bool)
    for k in layers:
        g = grids[k]
        x1, y1 = max(0, ox), max(0, oy)
        x2, y2 = min(g.shape[0], ox + rows), min(g.shape[1], oy + cols)
        if x1 < x2 and y1 < y2:
            block[x1 - ox:x2 - ox, y1 - oy:y2 - oy] |= g[x1:x2, y1:y2]
    if block.any():
        if mask.ndim == 3:
            mask[:, block] = -1
        else:
            mask[block] = -1
    return mask


def _wrap(fn, layers_of, kind):
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        mask = fn(*args, **kwargs)
        b = sig.bind(*args, **kwargs).arguments
        return _apply(mask, layers_of(b), b['x_min'], b['y_min'], kind)
    return wrapper


def _wrap_method(fn):
    @functools.wraps(fn)
    def wrapper(self, signals, target_signals, N, M, x_min, y_min):
        mask = fn(self, signals, target_signals, N, M, x_min, y_min)
        return _apply(mask, [self.layer], x_min, y_min, 'wire')
    return wrapper


def install(pkg_candidate_data):
    """ground_via.csv가 있으면 라우팅 masking 함수들을 ground via 차단이 포함되도록 감싼다."""
    path = _ground_via_path()
    if not os.path.exists(path):
        return False
    gv = pd.read_csv(path)
    x0, y0 = pkg_candidate_data['bump_x'].min(), pkg_candidate_data['bump_y'].min()
    nx = int((pkg_candidate_data['bump_x'].max() - x0) // UNIT) + 1
    ny = int((pkg_candidate_data['bump_y'].max() - y0) // UNIT) + 1
    _state['x0'], _state['y0'] = x0, y0
    _state['wire'], _state['via'] = _build(gv, x0, y0, nx, ny)

    import functions_sub
    originals, targets = {}, {}
    for k in range(1, NUM_LAYERS + 1):
        for name in (f'layer{k}_masking', f'layer{k}_masking_partial', f'layer{k}_masking_single', f'layer{k}_via_masking_single'):
            if hasattr(functions_sub, name):
                targets[name] = _wrap(getattr(functions_sub, name), lambda b, k=k: [k], 'wire')
    targets['make_masking_nodes_last'] = _wrap(functions_sub.make_masking_nodes_last, lambda b: [b['layer'] + 1], 'wire')
    targets['masking_node_for_via'] = _wrap(functions_sub.masking_node_for_via, lambda b: [b['layer1'], b['layer2']], 'via')
    for name in targets:
        originals[name] = getattr(functions_sub, name)

    # `from ... import *`로 여러 모듈에 같은 함수가 묶여 있으므로 모든 사용처의 이름을 교체
    for mod_name in ('functions_sub', 'functions', 'functions_LAG', 'functions_improve', 'functions_improve_with_failed', 'entities', '__main__'):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for name, wrapped in targets.items():
            if getattr(mod, name, None) is originals[name]:
                setattr(mod, name, wrapped)
    for mod_name, cls_name in (('functions_LAG', 'LAG'), ('functions_improve', 'improve'), ('functions_improve_with_failed', 'improve_with_failed')):
        cls = getattr(sys.modules[mod_name], cls_name)
        cls.layer_masking = _wrap_method(cls.layer_masking)

    print(f"[ground via] {len(gv)} ground vias loaded from {path}")
    return True
