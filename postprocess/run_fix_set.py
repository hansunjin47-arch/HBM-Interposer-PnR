# [revision 2026-11-17] 100% 연결 후처리(fix4 + 같은 신호 via 간격 보호 = fix_l4v.py)만 적용. bend 줄이기 없음.
#   runs/<패턴> 에 맞는 실행 중 미연결이 있는 것만 fix_l4v.py -> <OUT>/<rel> (step15). 이미 있으면 건너뜀. 원래 실행은 읽기만.
# 사용: python run_fix_set.py <OUT> <jobs> <runs 아래 glob 패턴 ...>   예) open_a11_st/case*  sens_*_st/case*
import os, sys, glob, subprocess, json
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
OUT, JOBS = sys.argv[1], int(sys.argv[2])
RUNS = sorted({os.path.relpath(p, os.path.join(ROOT, 'runs')) for pat in sys.argv[3:] for p in glob.glob(os.path.join(ROOT, 'runs', pat))
               if os.path.exists(os.path.join(p, 'metrics.json'))})
case = lambda r: int(os.path.basename(r).split('_')[0][4:])
RUNS.sort(key=lambda r: (case(r) != 1, -case(r)))
env = dict(os.environ, PYTHONIOENCODING='utf-8', HBM_NO_PLOT='1')

def one(rel):
    rd, fd = os.path.join(ROOT, 'runs', rel), os.path.join(HERE, OUT, rel)
    m0 = json.load(open(os.path.join(rd, 'metrics.json'), encoding='utf-8'))['total']
    if m0['n_routed'] >= m0['n_signals']:
        return rel, f"orig {m0['n_routed']}/{m0['n_signals']} (후처리 불필요)"
    if not os.path.exists(os.path.join(fd, 'metrics.json')):
        p = subprocess.run([sys.executable, '-X', 'utf8', os.path.join(HERE, 'fix_l4v.py'), rd, fd], capture_output=True, text=True,
                           encoding='utf-8', errors='replace', env=env)
        if not os.path.exists(os.path.join(fd, 'metrics.json')):
            return rel, 'FIX ERROR ' + p.stderr[-800:]
    t = json.load(open(os.path.join(fd, 'metrics.json'), encoding='utf-8'))['total']
    s = json.load(open(os.path.join(fd, 'fix_log.json'), encoding='utf-8'))['seconds']
    return rel, f"orig {m0['n_routed']}/{m0['n_signals']} -> fix {t['n_routed']}/{t['n_signals']} {s}s DRC {m0['n_spacing_pairs']}->{t['n_spacing_pairs']}"

print(len(RUNS), 'runs', flush=True)
with ThreadPoolExecutor(JOBS) as ex:
    for rel, msg in ex.map(one, RUNS):
        print(rel, msg, flush=True)
