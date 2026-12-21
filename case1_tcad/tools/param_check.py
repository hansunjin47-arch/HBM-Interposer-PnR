# 실행 폴더의 실제 파라미터를 논문 TABLE IV (Case 1) 와 대조. 사용: python param_check.py <run_dir> [case1|case25]
import sys, os, re
import pandas as pd

R = sys.argv[1]
KIND = sys.argv[2] if len(sys.argv) > 2 else 'case1'
pl = os.path.join(R, 'placement') if os.path.isdir(os.path.join(R, 'placement')) else R
rt = os.path.join(R, 'routing')


def num(s):
    try:
        return float(s)
    except Exception:
        return s


pp = os.path.join(pl, 'InputFiles', 'new_parameters.csv')
df = pd.read_csv(pp, encoding='cp949', dtype=str)
P = {k: num(v) for k, v in zip(df['name'], df['value'])}
setting = open(os.path.join(rt, 'setting.py'), encoding='utf-8', errors='replace').read()
ent = open(os.path.join(rt, 'entities.py'), encoding='utf-8', errors='replace').read()
srcs = ''.join(open(os.path.join(pl, f), encoding='utf-8', errors='replace').read() for f in os.listdir(pl) if f.endswith('.py'))


def sv(name):
    m = re.search(rf'^{name}\s*=\s*([0-9.]+)', setting, re.M)
    return float(m.group(1)) if m else None


m = re.search(r'cri_dist1 = max_group_lengths\[self.group\]\*([0-9.]+)/UNIT', ent)
rmax = float(m.group(1)) if m else None
gur = sorted(set(re.findall(r'model\.Params\.(MIPGap|Heuristics|TimeLimit) = ([0-9.]+)', srcs)))

if KIND == 'case1':
    T = [('w1..w5', (P['w1'], P['w2'], P['w3'], P['w4'], P['w5']), (1, 0.1, 0.01, 0.0001, 0.0001)),
         ('sigma_hat g1..g5 (skew_ratio)', tuple(P[f'skew_ratio_g{i}'] for i in range(1, 6)), (1.03, 1.03, 1.03, 1.07, 1.07)),
         ('alpha', P['alpha'], 1.1),
         ('L1/L3 max (um)', (P['L1_max'], P['L3_max']), (300, 300)),
         ('R_max (routing)', rmax, 1.03)]
else:
    T = [('w1..w3', (P['w1'], P['w2'], P['w3']), (1, 0.1, 0.01)),
         ('sigma_hat g1..g3 (skew_ratio)', tuple(P[f'skew_ratio_g{i}'] for i in range(1, 4)), (1.03, 1.07, 1.17)),
         ('R_max (routing)', rmax, 1.01)]
T += [('beta1..3', (P['beta1'], P['beta2'], P['beta3']), (0.5, 0.4, 0)),
      ('a1 crossing, a2 direction', (P['a1'], P['a2']), (1, 0.03)),
      ('a_spacing (code a4)', P['a4'], -0.05),
      ('a_PKG (code a3)', P['a3'], -30),
      ('b1, b2', (P['b1'], P['b2']), (0.5, 0.5)),
      ('N_IPP (greedy_repeat_run)', P['greedy_repeat_run'], 5),
      ('I_IPP max / stop', (P['iteration'], P['stop_iteration']), (5000, 500)),
      ('omega1 (NO_ROUTING)', sv('NO_ROUTING'), 500),
      ('omega2/omega3 (cell cost 1 per UNIT um, T_PENALTY)', (sv('UNIT'), sv('T_PENALTY')), (5, 0.1)),
      ('I_MIRP max / stop', (sv('MIRP_MAX_ITER'), sv('MIRP_STOP')), (1500, 100)),
      ('Gurobi MIPGap/Heuristics/TimeLimit', tuple(sorted(set(v for _, v in gur))), None)]


def same(a, b):
    if b is None:
        return True
    a = a if isinstance(a, tuple) else (a,)
    b = b if isinstance(b, tuple) else (b,)
    try:
        return len(a) == len(b) and all(abs(float(x) - float(y)) < 1e-9 for x, y in zip(a, b))
    except Exception:
        return False


ok_all = True
print(f'param check {R} ({KIND})')
for name, got, want in T:
    ok = same(got, want)
    ok_all &= ok
    print(f"{'OK ' if ok else 'BAD'} {name:50s} used={got} paper={want}")
print('Gurobi params found:', gur)
print('ALL_OK' if ok_all else 'MISMATCH')
print('논문 미기재(원래 값 유지):', {k: P.get(k) for k in ['short_ratio', 'long_ratio', 'via1_gap', 'via2_gap', 'via3_gap', 'neigh_box_size',
                                                  'destroy_dist1', 'destroy_num1', 'destroy_dist2', 'destroy_num2', 'c1', 'c2', 'd1', 'd2', 'BASE_x_unit', 'BASE_y_unit']})
