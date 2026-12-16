"""Convert an HBM-Interposer-Benchmark instance into the input format of this code.

Usage:
    python convert_benchmark.py <benchmark_instance_dir> <N> [out_root]

<benchmark_instance_dir> holds base_bump.csv, pkg_bump_candidate.csv and (optionally) ground_via.csv.
The output is written to <out_root>/instance_case1_<N>/ (default out_root: "../benchmark datasets/data/case1").
"""
import os
import sys

import pandas as pd

NUM_LAYERS = 4
OFFSET = 6250  # benchmark layout spans -6250..6250 um; this code uses 0..12500 um
SIGMA = {'G1': 0.05, 'G2': 0.05, 'G3': 0.05, 'G4': 0.10, 'G5': 0.10}
YAML = """routing:
  rho:
    M1: 0.2
    M2: null
    M3: 0.2
    M4: null
  sigma:
{sigma}
"""


def main():
    src, n = sys.argv[1], sys.argv[2]
    out_root = sys.argv[3] if len(sys.argv) > 3 else os.path.join('..', 'benchmark datasets', 'data', 'case1')
    out = os.path.join(out_root, f'instance_case1_{n}')
    os.makedirs(out, exist_ok=True)

    base = pd.read_csv(os.path.join(src, 'base_bump.csv'), dtype={'signal': str})
    pkg = pd.read_csv(os.path.join(src, 'pkg_bump_candidate.csv'))
    x0 = y0 = -OFFSET

    rows, k = [], 0
    for r in base.itertuples(index=False):
        if r.group == 'dummy':
            k += 1
            rows.append(('dummy', f'null_{k:05d}', r.x - x0, r.y - y0))
        else:
            g = 'G' + r.group.replace('group', '')
            rows.append((g, r.signal.rsplit('_', 1)[-1], r.x - x0, r.y - y0))
    pd.DataFrame(rows, columns=['group', 'micro_id', 'micro_x', 'micro_y']).to_csv(
        os.path.join(out, 'micro_bump.csv'), index=False)

    pd.DataFrame({'candidate_id': range(len(pkg)), 'C4_x': pkg['x'] - x0, 'C4_y': pkg['y'] - y0}).to_csv(
        os.path.join(out, 'C4_candidate.csv'), index=False)

    gv_path = os.path.join(src, 'ground_via.csv')
    if os.path.exists(gv_path):
        gv = pd.read_csv(gv_path)
        lf = gv['layer_from'].astype(str).str.lstrip('L').astype(int)
        lt = gv['layer_to'].astype(str).str.lstrip('L').astype(int)
        # Benchmark: L1 = base bump side. This code: layer 1 = PKG bump side.
        pd.DataFrame({'gv_id': gv['gv_id'], 'x': gv['x'] - x0, 'y': gv['y'] - y0, 'diameter': gv['diameter'],
                      'layer_from': NUM_LAYERS + 1 - lt, 'layer_to': NUM_LAYERS + 1 - lf}).to_csv(
            os.path.join(out, 'ground_via.csv'), index=False)

    sigma = '\n'.join(f'    {g}: {v}' for g, v in SIGMA.items())
    with open(os.path.join(out, f'input_case1_{n}.yaml'), 'w', encoding='utf-8') as f:
        f.write(YAML.format(sigma=sigma))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
