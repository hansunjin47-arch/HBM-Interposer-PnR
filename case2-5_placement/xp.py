"""
xp.py - 리비전 실험용 공통 유틸리티 (시드, 파라미터 덮어쓰기, 단계별 타이머, LNS 로그)

모든 기능은 환경 변수로 제어되므로, 아무것도 설정하지 않고 실행하면
원래 코드와 똑같이 동작합니다 (시드 42, 덮어쓰기 없음, 로그 파일만 추가 생성).

  HBM_SEED        : 난수 시드 (기본 42)
  HBM_OVERRIDES   : 파라미터 덮어쓰기 JSON. 예) {"route": {"T_PENALTY": 1.0}}
  HBM_OUT_DIR     : 타이밍/LNS 로그를 저장할 폴더 (기본: 현재 폴더)
  HBM_STAGE       : 로그 파일 이름 접두어 (placement / routing)
  HBM_NO_PLOT     : 1 이면 그림 저장 생략 (시간 측정용 실행에 권장)
  HBM_GRB_THREADS : Gurobi Threads 파라미터 (기본: Gurobi 기본값 = 전체 코어)
"""
import os
import sys
import json
import time
import atexit
import random

import numpy as np

SEED = int(os.environ.get("HBM_SEED", "42"))
NO_PLOT = os.environ.get("HBM_NO_PLOT", "0") == "1"
OUT_DIR = os.environ.get("HBM_OUT_DIR", ".")
STAGE = os.environ.get("HBM_STAGE", "run")
GRB_THREADS = os.environ.get("HBM_GRB_THREADS", "")

try:
    OVERRIDES = json.loads(os.environ.get("HBM_OVERRIDES", "{}") or "{}")
except json.JSONDecodeError:
    print("[xp] HBM_OVERRIDES JSON 형식 오류 - 무시합니다.", file=sys.stderr)
    OVERRIDES = {}

_seeded = False


def seed_all():
    """Python random, numpy 난수 시드를 고정합니다 (여러 번 불러도 한 번만 적용)."""
    global _seeded
    if _seeded:
        return SEED
    random.seed(SEED)
    np.random.seed(SEED)
    _seeded = True
    return SEED


def apply_overrides(g, section):
    """모듈 전역 변수(dict) g 에서 OVERRIDES[section] 에 있는 이름만 바꿉니다.
    존재하지 않는 이름은 오타일 가능성이 높으므로 에러를 냅니다."""
    values = OVERRIDES.get(section, {})
    for k, v in values.items():
        if k not in g:
            raise KeyError(f"[xp] '{section}.{k}' 는 존재하지 않는 파라미터입니다.")
        g[k] = type(g[k])(v) if isinstance(g[k], (int, float)) and not isinstance(g[k], bool) else v
        print(f"[xp] override {section}.{k} = {g[k]}")
    return g


def gurobi_params(model):
    """Gurobi 모델에 시드와 (지정된 경우) 스레드 수를 적용합니다."""
    model.Params.Seed = SEED % 2_000_000_000
    if GRB_THREADS:
        model.Params.Threads = int(GRB_THREADS)
    return model


# ----------------------------------------------------------------------
# 단계별 타이머: begin(label) 이 이전 구간을 닫고 새 구간을 엽니다.
# 같은 label 이 여러 번 나오면 시간이 합산됩니다. 구간 합 = 전체 시간.
# ----------------------------------------------------------------------
_T0 = time.perf_counter()
_cur_label = "startup (import)"
_cur_start = _T0
_order = []
_acc = {}
_counts = {}


def _close(now):
    global _cur_label
    if _cur_label is None:
        return
    if _cur_label not in _acc:
        _order.append(_cur_label)
        _acc[_cur_label] = 0.0
        _counts[_cur_label] = 0
    _acc[_cur_label] += now - _cur_start
    _counts[_cur_label] += 1


_last_prog = [0.0]


def _progress(text, force=False):
    """실행기(run_experiments.py)가 창에 보여줄 현재 진행 상황을 파일 한 줄로 남깁니다 (최대 3초에 1번)."""
    now = time.perf_counter()
    if not force and now - _last_prog[0] < 3:
        return
    _last_prog[0] = now
    try:
        with open(os.path.join(OUT_DIR, f"progress_{STAGE}.txt"), "w", encoding="utf-8") as f:
            f.write(text)
    except OSError:
        pass


def begin(label):
    """현재 구간을 끝내고 label 이름의 새 구간을 시작합니다."""
    global _cur_label, _cur_start
    now = time.perf_counter()
    _close(now)
    _cur_label, _cur_start = label, now
    _progress(label, force=True)


def current_label():
    return _cur_label


# ----------------------------------------------------------------------
# LNS 로그: 반복마다 (경과 시간, 반복 번호, 현재 목적값, 최고 목적값)을 기록
# ----------------------------------------------------------------------
_lns_rows = []      # (stage_label, call_no, t_elapsed, iter, cur_obj, best_obj)
_lns_summary = []   # 각 LNS 호출의 종료 요약
_lns_call = {"n": 0, "label": None, "start": None, "init": None}


def lns_start(init_obj=None):
    _lns_call["n"] += 1
    _lns_call["label"] = _cur_label
    _lns_call["start"] = time.perf_counter()
    _lns_call["init"] = _to_float(init_obj)


def lns_iter(it, cur_obj, best_obj):
    if _lns_call["start"] is None:
        lns_start()
    _b = _to_float(best_obj)
    _progress(f"{_lns_call['label']} | LNS {int(it) + 1}회 | 최고 {'-' if _b is None else f'{_b:.1f}'}")
    _lns_rows.append((_lns_call["label"], _lns_call["n"],
                      round(time.perf_counter() - _lns_call["start"], 4),
                      int(it), _to_float(cur_obj), _to_float(best_obj)))


def lns_end(last_iter, no_improve, max_iter, max_no_improve, best_obj=None, converged=False):
    """LNS 종료 원인을 기록합니다: converged(목표 달성) / no_improve / max_iter."""
    if converged:
        reason = "converged"
    elif max_no_improve is not None and no_improve >= max_no_improve:
        reason = "no_improve"
    elif last_iter is not None and last_iter >= max_iter - 1:
        reason = "max_iter"
    else:
        reason = "other"
    start = _lns_call["start"] or time.perf_counter()
    _lns_summary.append({
        "stage": _lns_call["label"], "call": _lns_call["n"],
        "iterations": None if last_iter is None else int(last_iter) + 1,
        "max_iter": max_iter, "no_improve_at_end": no_improve, "max_no_improve": max_no_improve,
        "stop_reason": reason, "init_obj": _lns_call["init"], "best_obj": _to_float(best_obj),
        "seconds": round(time.perf_counter() - start, 3),
    })
    _lns_call["start"] = None


def _to_float(x):
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _dump():
    now = time.perf_counter()
    _close(now)
    os.makedirs(OUT_DIR, exist_ok=True)
    timing = {
        "seed": SEED,
        "stage": STAGE,
        "total_seconds": round(now - _T0, 3),
        "segments": [{"label": k, "seconds": round(_acc[k], 3), "count": _counts[k]} for k in _order],
    }
    with open(os.path.join(OUT_DIR, f"timing_{STAGE}.json"), "w", encoding="utf-8") as f:
        json.dump(timing, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, f"lns_summary_{STAGE}.json"), "w", encoding="utf-8") as f:
        json.dump(_lns_summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, f"lns_trace_{STAGE}.csv"), "w", encoding="utf-8") as f:
        f.write("stage,call,t_sec,iter,cur_obj,best_obj\n")
        for r in _lns_rows:
            f.write(",".join("" if v is None else str(v).replace(",", ";") for v in r) + "\n")


atexit.register(_dump)

# 그림 저장 생략 옵션: 창이 뜨지 않도록 비대화형 백엔드만 지정합니다.
# (pyplot 을 여기서 미리 import 하면 일부 환경에서 matplotlib 이 반쯤 로드된 상태로 남아 오류가 나므로
#  import 하지 않습니다. 라우팅의 plotting_* 함수는 NO_PLOT 일 때 바로 return 합니다.)
if NO_PLOT:
    os.environ.setdefault("MPLBACKEND", "Agg")

seed_all()
