"""
xp_metrics.py - 라우팅 최종 결과(pkl)에서 논문 지표를 계산합니다.

사용법 (라우팅 폴더 안에서):
    python xp_metrics.py <version> <출력폴더> [step]

계산 방식은 '코드 공유/3. 결과 분석/routing_plotting.py' 와 같습니다.
  - 길이: 직진 1칸 = UNIT, 대각 1칸 = sqrt(2)*UNIT [um]
          L1 에서 BASE/2, L4 에서 PKG/2 를 뺀 값(trimmed)과 빼지 않은 값(raw)을 모두 저장
  - Bend: 같은 레이어 안에서 이동 방향이 바뀔 때마다 1회 (45도 전환 1회 = 1)
  - Dev : (max TW - min TW) / min TW * 100, 4개 레이어가 모두 라우팅된 신호만 사용
출력:
  metrics.json         : 그룹별/전체 요약
  signals_metrics.csv  : 신호별 레이어 길이, bend, 라우팅 여부
"""
import os
import sys
import json
import math
import pickle

sys.path.insert(0, os.getcwd())
from setting import UNIT, BASE, PKG  # noqa: E402  (grid 단위 값: 실제 um = 값 * UNIT)
import entities  # noqa: E402,F401  (pickle 복원에 필요)

SQRT2 = math.sqrt(2)


def route_metrics(route):
    """한 레이어 경로의 (길이[um], bend 수)."""
    if len(route) < 2:
        return 0.0, 0
    length, bends, prev = 0.0, 0, None
    px, py = route[0]
    for x, y in route[1:]:
        length += SQRT2 * UNIT if (px != x and py != y) else UNIT
        d = ((x > px) - (x < px), (y > py) - (y < py))
        if prev is not None and d != prev:
            bends += 1
        prev = d
        px, py = x, y
    return length, bends


def main(version, out_dir, step="14"):
    with open(f"./pkl/signals_{version}_step{step}.pkl", "rb") as f:
        signals = pickle.load(f)

    base_um, pkg_um = BASE * UNIT, PKG * UNIT
    rows = []
    for idx, sig in signals.items():
        lens, bends, routed = [], [], []
        for layer in range(4):
            r = sig.layer_routes[layer]
            L, b = route_metrics(r)
            lens.append(L)
            bends.append(b)
            # 길이 0 구간(via 가 바로 위아래로 겹치는 경우)은 점 1개짜리 경로로 저장됨 -> 라우팅 완료로 봄
            stacked = len(r) == 1 and tuple(sig.via_coords[layer]) == tuple(sig.via_coords[layer + 1])
            routed.append(len(r) >= 2 or stacked)
        # 레이어 사이 연결(이전 레이어 끝점 == 다음 레이어 시작점) 확인
        cont = all(
            routed[l] and routed[l + 1] and tuple(sig.layer_routes[l][-1]) == tuple(sig.layer_routes[l + 1][0])
            for l in range(3)
        )
        raw = sum(lens)
        trimmed = raw - (base_um / 2 if routed[0] else 0) - (pkg_um / 2 if routed[3] else 0)
        rows.append({
            "netname": sig.netname, "group": sig.group,
            "L1_um": lens[0], "L2_um": lens[1], "L3_um": lens[2], "L4_um": lens[3],
            "TW_raw_um": raw, "TW_um": trimmed,
            "bend_L1": bends[0], "bend_L2": bends[1], "bend_L3": bends[2], "bend_L4": bends[3],
            "bend": sum(bends),
            "routed_L1": routed[0], "routed_L2": routed[1], "routed_L3": routed[2], "routed_L4": routed[3],
            "routed_all": all(routed), "continuous": cont,
        })

    groups = sorted({r["group"] for r in rows})
    gsum = []
    for g in groups:
        rg = [r for r in rows if r["group"] == g]
        ok = [r for r in rg if r["routed_all"]]
        tw = [r["TW_um"] for r in ok]
        dev = (max(tw) - min(tw)) / min(tw) * 100 if tw and min(tw) > 0 else None
        gsum.append({
            "group": g, "n_signals": len(rg), "n_routed": len(ok),
            "completion_pct": 100 * len(ok) / len(rg) if rg else None,
            "dev_pct": dev,
            "TW_min_um": min(tw) if tw else None, "TW_max_um": max(tw) if tw else None,
            "skew_um": (max(tw) - min(tw)) if tw else None,
            "WL_um": sum(r["TW_um"] for r in ok),
            "WL_raw_um": sum(r["TW_raw_um"] for r in ok),
            "bend": sum(r["bend"] for r in ok),
            "bend_per_signal": (sum(r["bend"] for r in ok) / len(ok)) if ok else None,
            "n_discontinuous": sum(1 for r in ok if not r["continuous"]),
        })
    n = len(rows)
    n_ok = sum(1 for r in rows if r["routed_all"])
    total = {
        "n_signals": n, "n_routed": n_ok, "completion_pct": 100 * n_ok / n if n else None,
        "WL_um": sum(g["WL_um"] for g in gsum), "bend": sum(g["bend"] for g in gsum),
        "layer_completion_pct": {f"L{l+1}": 100 * sum(1 for r in rows if r[f"routed_L{l+1}"]) / n for l in range(4)} if n else {},
        "n_discontinuous": sum(1 for r in rows if r["routed_all"] and not r["continuous"]),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"version": version, "step": step, "total": total, "groups": gsum}, f, ensure_ascii=False, indent=1)
    keys = list(rows[0].keys()) if rows else []
    with open(os.path.join(out_dir, "signals_metrics.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    print(json.dumps(total, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "14")
