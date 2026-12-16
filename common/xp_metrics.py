"""
xp_metrics.py - 라우팅 최종 결과(pkl)에서 논문 지표를 계산합니다.

사용법 (라우팅 폴더 안에서):
    python xp_metrics.py <version> <출력폴더> [step]

계산 방식은 '코드 공유/3. 결과 분석/routing_plotting.py' 와 같습니다.
  - 길이: 직진 1칸 = UNIT, 대각 1칸 = sqrt(2)*UNIT [um]
          L1 에서 BASE/2, L4 에서 PKG/2 를 뺀 값(trimmed)과 빼지 않은 값(raw)을 모두 저장
  - Bend: 같은 레이어 안에서 이동 방향이 바뀔 때마다 1회 (45도 전환 1회 = 1)
  - Dev : (max TW - min TW) / min TW * 100, 4개 레이어가 모두 라우팅된 신호만 사용
[revision 11/9]
  - 끝점 보정: 위층 경로의 끝점과 아래층 경로의 시작점이 격자 1칸(UNIT) 이하로 어긋나면
    위층 경로 끝에 아래층 시작점을 이어 붙인다. (LNS/LAG 국소 격자 원점이 TSV 좌표 때문에
    전체 격자와 반 칸 어긋나 L1 끝이 via1 중심에서 2~4 um 빗나가는 문제 보정)
    보정한 개수는 n_snapped_endpoints 로 기록한다. 1칸보다 크게 어긋난 것은 보정하지 않는다.
  - 간격 검사: 층마다 서로 다른 신호의 배선 중심선 간격이 L_L*UNIT 보다 작은 쌍(spacing)과
    서로 닿거나 교차하는 쌍(crossing)을 센다. (선-선 검사만, via-선 검사는 하지 않음)
출력:
  metrics.json         : 그룹별/전체 요약
  signals_metrics.csv  : 신호별 레이어 길이, bend, 라우팅 여부
  drc_pairs.csv        : 간격 위반/교차 쌍 목록
"""
import os
import sys
import json
import math
import pickle

import numpy as np

sys.path.insert(0, os.getcwd())
from setting import UNIT, BASE, PKG, L_L  # noqa: E402  (grid 단위 값: 실제 um = 값 * UNIT)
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
        d = (int(x > px) - int(x < px), int(y > py) - int(y < py))  # [revision] numpy 값이어도 동작하도록 int 변환
        if prev is not None and d != prev:
            bends += 1
        prev = d
        px, py = x, y
    return length, bends


def is_routed(sig, layer):
    r = sig.layer_routes[layer]
    stacked = len(r) == 1 and tuple(sig.via_coords[layer]) == tuple(sig.via_coords[layer + 1])
    return len(r) >= 2 or stacked


def snap_endpoints(signals):
    """[revision] 위층 끝점과 아래층 시작점이 1칸 이하로 어긋나면 이어 붙인다."""
    n, max_gap = 0, 0.0
    for sig in signals.values():
        for l in range(3):
            a, b = sig.layer_routes[l], sig.layer_routes[l + 1]
            if not (is_routed(sig, l) and is_routed(sig, l + 1)):
                continue
            pa = np.asarray(a[-1], dtype=np.float64)
            pb = np.asarray(b[0], dtype=np.float64)
            if tuple(pa) == tuple(pb):
                continue
            gap = float(np.max(np.abs(pa - pb)))
            if gap <= UNIT + 1e-6:
                sig.layer_routes[l] = np.vstack([np.asarray(a, dtype=np.float64), pb[None, :]])
                n += 1
                max_gap = max(max_gap, gap)
    return n, max_gap


def _dense(route, n=9):
    r = np.asarray(route, dtype=np.float64)
    if len(r) < 2:
        return r
    t = np.linspace(0.0, 1.0, n)
    seg = r[:-1, None, :] + (r[1:, None, :] - r[:-1, None, :]) * t[None, :, None]
    return seg.reshape(-1, 2)


def drc_check(signals, layer, space_um, tol=0.5):
    """[revision] 서로 다른 신호의 같은 층 배선 사이 최소 중심 간격 검사."""
    from scipy.spatial import cKDTree
    keys = [k for k, s in signals.items() if len(s.layer_routes[layer]) >= 2]
    if len(keys) < 2:
        return []
    verts, labs = [], []
    for k in keys:
        v = np.asarray(signals[k].layer_routes[layer], dtype=np.float64)
        verts.append(v)
        labs.append(np.full(len(v), k))
    V = np.vstack(verts)
    L = np.concatenate(labs)
    # 후보 쌍: 꼭짓점 사이 거리가 (기준 + 한 칸 대각) 이내인 서로 다른 신호
    pairs = cKDTree(V).query_pairs(space_um + SQRT2 * UNIT, output_type="ndarray")
    if len(pairs) == 0:
        return []
    la, lb = L[pairs[:, 0]], L[pairs[:, 1]]
    m = la != lb
    cand = np.unique(np.sort(np.stack([la[m], lb[m]], axis=1), axis=1), axis=0)
    out = []
    dense = {}
    for a, b in cand:
        for k in (a, b):
            if k not in dense:
                dense[k] = _dense(signals[k].layer_routes[layer])
        d, _ = cKDTree(dense[b]).query(dense[a], k=1)
        dmin = float(np.min(d))
        if dmin < space_um - tol:
            out.append((int(a), int(b), dmin, "crossing" if dmin < tol else "spacing"))
    return out


def main(version, out_dir, step="14"):
    with open(f"./pkl/signals_{version}_step{step}.pkl", "rb") as f:
        signals = pickle.load(f)

    n_snapped, max_gap = snap_endpoints(signals)  # [revision]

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
            routed.append(is_routed(sig, layer))
        # 레이어 사이 연결(이전 레이어 끝점 == 다음 레이어 시작점) 확인
        cont = all(
            routed[l] and routed[l + 1] and tuple(np.asarray(sig.layer_routes[l][-1], dtype=np.float64)) == tuple(np.asarray(sig.layer_routes[l + 1][0], dtype=np.float64))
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

    # [revision] 층별 간격 검사
    space_um = L_L * UNIT
    drc_rows, drc_sum = [], {}
    for layer in range(4):
        res = drc_check(signals, layer, space_um)
        drc_sum[f"L{layer+1}"] = {"spacing_pairs": sum(1 for r in res if r[3] == "spacing"),
                                  "crossing_pairs": sum(1 for r in res if r[3] == "crossing")}
        for a, b, d, kind in res:
            drc_rows.append((layer + 1, signals[a].netname, signals[b].netname, d, kind))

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
        "n_snapped_endpoints": n_snapped, "max_snapped_gap_um": max_gap,  # [revision]
        "drc_space_um": space_um, "drc": drc_sum,  # [revision]
        "n_spacing_pairs": sum(v["spacing_pairs"] for v in drc_sum.values()),
        "n_crossing_pairs": sum(v["crossing_pairs"] for v in drc_sum.values()),
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"version": version, "step": step, "total": total, "groups": gsum}, f, ensure_ascii=False, indent=1)
    keys = list(rows[0].keys()) if rows else []
    with open(os.path.join(out_dir, "signals_metrics.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in keys) + "\n")
    with open(os.path.join(out_dir, "drc_pairs.csv"), "w", encoding="utf-8") as f:
        f.write("layer,net_a,net_b,min_center_dist_um,kind\n")
        for r in drc_rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]:.3f},{r[4]}\n")
    print(json.dumps(total, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "14")
