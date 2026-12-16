import argparse
import csv
import json
import pickle

from setting import DIFFICULTY, INSTANCE_NAME

OUTPUT_DIR = f'../4. 결과/{DIFFICULTY}'

REVERSE_GROUP_MAP = {'group1': 'G1', 'group2': 'G2', 'group3': 'G3', 'group4': 'G4', 'group5': 'G5'}


def _load_micro_id_padding(instance_dir):
    """Map (group_letter, int(micro_id)) -> original zero-padded micro_id string,
    read straight from the CSV text (matches validator.py's csv.DictReader reading,
    unlike pandas which silently strips leading zeros from numeric-looking columns)."""
    mapping = {}
    path = f'{instance_dir}/micro_bump.csv'
    with open(path, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            try:
                mapping[(row['group'], int(row['micro_id']))] = row['micro_id']
            except ValueError:
                continue  # dummy bump rows (micro_id like 'null_00001'), not real signals
    return mapping


_INSTANCE_DIR = f'../../benchmark datasets/data/{DIFFICULTY}/{INSTANCE_NAME}'
_MICRO_ID_PADDING = _load_micro_id_padding(_INSTANCE_DIR)


def convert_netname(netname):
    group, micro_id = netname.split('_', 1)
    group_letter = REVERSE_GROUP_MAP.get(group, group)
    padded_id = _MICRO_ID_PADDING.get((group_letter, int(micro_id)), micro_id)
    return f"{group_letter}_{padded_id}"

def _sign(v):
    return (v > 0) - (v < 0)

def simplify_collinear(points):
    # validator expects waypoints only at turns; our A* path lists every grid cell, so collapse straight runs.
    pts = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
    if len(pts) <= 2:
        return pts
    simplified = [pts[0]]
    for i in range(1, len(pts) - 1):
        d1 = (_sign(pts[i][0] - pts[i - 1][0]), _sign(pts[i][1] - pts[i - 1][1]))
        d2 = (_sign(pts[i + 1][0] - pts[i][0]), _sign(pts[i + 1][1] - pts[i][1]))
        if d1 != d2:
            simplified.append(pts[i])
    simplified.append(pts[-1])
    return simplified

def export_routing_json(version, step, out_path):
    with open(f'{OUTPUT_DIR}/pkl/signals_{version}_step{step}.pkl', 'rb') as f:
        signals = pickle.load(f)

    nets = []
    for sig in signals.values():
        num_layers = len(sig.layer_routes)

        # 우리 layer_routes는 micro->C4 방향(layer1=micro쪽)이지만,
        # validator의 m1..mL은 C4->micro 방향(m1=C4쪽)이므로 순서와 방향을 모두 뒤집는다.
        entry = {"netname": convert_netname(sig.netname)}
        for our_layer_idx in range(num_layers):
            route = sig.layer_routes[our_layer_idx]
            if len(route) < 2:
                continue  # incomplete route — validator will catch as infeasible
            m_idx = num_layers - our_layer_idx  # our layer i (1-indexed) -> m(L-i+1)
            pts = [(float(x), float(y)) for x, y in reversed(route)]
            entry[f"m{m_idx}"] = [list(p) for p in simplify_collinear(pts)]
        nets.append(entry)

    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(nets, f, indent=2)

    print(f"wrote {len(nets)} nets to {out_path}")

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', required=True, help="routing version (matches pkl filename, e.g. instance_1)")
    ap.add_argument('--step', default='14', help="pkl step suffix to load (default: 14, the final step)")
    ap.add_argument('-o', '--output', required=True, help="output JSON path")
    args = ap.parse_args()

    export_routing_json(args.version, args.step, args.output)
