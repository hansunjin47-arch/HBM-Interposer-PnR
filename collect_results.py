"""
collect_results.py - runs/ 아래 모든 실행 결과를 엑셀 하나로 모읍니다.

사용법
  python collect_results.py                 # runs/ 전체 -> results/results_YYYYMMDD_HHMM.xlsx
  python collect_results.py --tags base tp1 # 특정 실험만

시트 구성
  Summary_case : 실험(tag) x 케이스별 평균 ± 표준편차 (WL, Bend, 완료율, CPU 시간)  <- 논문 표용
  Summary_group: 실험 x 케이스 x 그룹별 평균 ± 표준편차 (Dev, WL, Bend, Bend/신호)
  Runs         : 실행 1건당 1행 (상태, 시드, 전체 지표, 시간)
  Groups       : 실행 x 그룹 원자료
  Timing       : 실행 x 단계별 시간 (구간 합 = 전체 시간, 차이는 check 열)
  Timing_mean  : 실험 x 케이스별 단계 평균 시간  <- Appendix C 표용
  LNS          : LNS 호출별 반복 수, 종료 원인(converged/no_improve/max_iter), 시작/최종 목적값
  LNS_stop     : 종료 원인 비율 요약  <- R1-8 대응용
  Params       : 실행별로 적용된 파라미터
  Failed       : 실패/타임아웃 실행 목록
LNS 반복 기록(품질-시간 곡선용)은 용량 때문에 runs/.../lns_trace_*.csv 에 그대로 둡니다.
"""
import argparse
import glob
import json
import os
import time

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))


def jload(p, default=None):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def mean_sd(df, keys, cols):
    g = df.groupby(keys)[cols]
    out = g.agg(["mean", "std", "min", "max", "count"])
    out.columns = [f"{c}_{s}" for c, s in out.columns]
    return out.reset_index()


SENS_COLS = ["completion_pct", "WL_um", "bend", "bend_per_signal", "CPU_placement_s", "CPU_routing_s", "CPU_total_s"]


def sensitivity(ok, base):
    """실험(tag) x 케이스별 평균과 기준(base) 대비 변화율(%), 기준의 시드 간 범위(min~max)를 한 표로."""
    m = ok.groupby(["tag", "case"])[SENS_COLS].mean()
    b = ok[ok["tag"] == base].groupby("case")[SENS_COLS]
    bmean, bmin, bmax = b.mean(), b.min(), b.max()
    rows = []
    for (tag, case), r in m.iterrows():
        row = {"tag": tag, "case": case, "n_seeds": int(((ok["tag"] == tag) & (ok["case"] == case)).sum())}
        for c in SENS_COLS:
            row[c] = r[c]
            if case in bmean.index and pd.notna(bmean.loc[case, c]) and bmean.loc[case, c]:
                row[f"{c}_chg_pct"] = round((r[c] - bmean.loc[case, c]) / bmean.loc[case, c] * 100, 2)
                # 기준 실험의 시드 간 범위 안에 있으면 '시드 변동 이내'
                row[f"{c}_in_seed_range"] = bool(bmin.loc[case, c] <= r[c] <= bmax.loc[case, c])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["case", "tag"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*")
    ap.add_argument("--out", default=None)
    ap.add_argument("--base", default=None, help="민감도 기준 실험 tag (Sensitivity 시트 생성)")
    args = ap.parse_args()

    run_dirs = sorted(glob.glob(os.path.join(ROOT, "runs", "*", "case*_seed*")))
    if args.tags:
        run_dirs = [d for d in run_dirs if os.path.basename(os.path.dirname(d)) in args.tags]
    if not run_dirs:
        raise SystemExit("runs/ 아래에 결과가 없습니다.")

    runs, groups, timing, lns, params, failed = [], [], [], [], [], []
    for d in run_dirs:
        st = jload(os.path.join(d, "status.json"), {})
        tag, case, seed = st.get("tag"), st.get("case"), st.get("seed")
        key = {"tag": tag, "case": case, "seed": seed}
        params.append({**key, "profile": st.get("profile"), "threads": st.get("threads"),
                       "place_params": json.dumps(st.get("place_params", {}), ensure_ascii=False),
                       "overrides": json.dumps(st.get("xp_overrides", {}), ensure_ascii=False)})
        tp = jload(os.path.join(d, "timing_placement.json"), {})
        tr = jload(os.path.join(d, "timing_routing.json"), {})
        cpu_p, cpu_r = tp.get("total_seconds"), tr.get("total_seconds")
        m = jload(os.path.join(d, "metrics.json"), {})
        tot = m.get("total", {})
        runs.append({**key, "status": st.get("status"),
                     "CPU_placement_s": cpu_p, "CPU_routing_s": cpu_r,
                     "CPU_total_s": (cpu_p or 0) + (cpu_r or 0) if cpu_p and cpu_r else None,
                     # 프로세스 시작~종료 벽시계 시간 (파이썬 실행·라이브러리 import 포함)
                     "wall_placement_s": (st.get("placement") or {}).get("wall_seconds"),
                     "wall_routing_s": (st.get("routing") or {}).get("wall_seconds"),
                     "n_signals": tot.get("n_signals"), "n_routed": tot.get("n_routed"),
                     "completion_pct": tot.get("completion_pct"),
                     **{f"completion_{k}_pct": v for k, v in (tot.get("layer_completion_pct") or {}).items()},
                     "WL_um": tot.get("WL_um"), "bend": tot.get("bend"),
                     "bend_per_signal": (tot["bend"] / tot["n_routed"]) if tot.get("n_routed") else None,
                     "n_discontinuous": tot.get("n_discontinuous"),
                     "started": st.get("started"), "finished": st.get("finished")})
        if st.get("status") != "ok":
            failed.append({**key, "status": st.get("status"),
                           "placement": json.dumps(st.get("placement")), "routing": json.dumps(st.get("routing")),
                           "dir": d})
        for g in m.get("groups", []):
            groups.append({**key, **g})
        for stage, t in (("placement", tp), ("routing", tr)):
            segs = t.get("segments", [])
            for s in segs:
                timing.append({**key, "stage": stage, "label": s["label"], "seconds": s["seconds"], "count": s["count"]})
            if t:
                timing.append({**key, "stage": stage, "label": "TOTAL", "seconds": t["total_seconds"], "count": 1})
                timing.append({**key, "stage": stage, "label": "check (TOTAL - sum)",
                               "seconds": round(t["total_seconds"] - sum(s["seconds"] for s in segs), 3), "count": 0})
        for stage in ("placement", "routing"):
            for r in jload(os.path.join(d, f"lns_summary_{stage}.json"), []) or []:
                lns.append({**key, "process": stage, **r})

    df_runs = pd.DataFrame(runs)
    df_groups = pd.DataFrame(groups)
    df_timing = pd.DataFrame(timing)
    df_lns = pd.DataFrame(lns)
    ok = df_runs[df_runs["status"] == "ok"]

    sheets = {}
    if len(ok):
        sheets["Summary_case"] = mean_sd(ok, ["tag", "case"],
                                         ["WL_um", "bend", "bend_per_signal", "completion_pct", "CPU_placement_s", "CPU_routing_s", "CPU_total_s"])
    if len(df_groups):
        okg = df_groups.merge(ok[["tag", "case", "seed"]], on=["tag", "case", "seed"])
        if len(okg):
            sheets["Summary_group"] = mean_sd(okg, ["tag", "case", "group"],
                                              ["dev_pct", "skew_um", "WL_um", "bend", "bend_per_signal", "completion_pct"])
    if args.base and len(ok):
        sheets["Sensitivity"] = sensitivity(ok, args.base)
    sheets["Runs"] = df_runs
    sheets["Groups"] = df_groups
    sheets["Timing"] = df_timing
    if len(df_timing):
        okt = df_timing.merge(ok[["tag", "case", "seed"]], on=["tag", "case", "seed"])
        if len(okt):
            tm = okt.groupby(["tag", "case", "stage", "label"], sort=False)["seconds"].agg(["mean", "std", "count"]).reset_index()
            sheets["Timing_mean"] = tm
    sheets["LNS"] = df_lns
    if len(df_lns):
        sheets["LNS_stop"] = (df_lns.groupby(["tag", "case", "process", "stop_reason"]).size()
                              .rename("n_calls").reset_index())
    sheets["Params"] = pd.DataFrame(params)
    sheets["Failed"] = pd.DataFrame(failed) if failed else pd.DataFrame([{"note": "실패한 실행 없음"}])

    note = pd.DataFrame([{"note": "이 실행에는 기록이 없습니다 (리비전_실험 코드로 실행하면 자동으로 채워짐)"}])
    for k in ("Timing", "LNS", "Groups"):
        if k in sheets and len(sheets[k]) == 0:
            sheets[k] = note

    out = args.out or os.path.join(ROOT, "results", f"results_{time.strftime('%Y%m%d_%H%M')}.xlsx")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    engine = None
    for cand in ("openpyxl", "xlsxwriter"):
        try:
            __import__(cand)
            engine = cand
            break
        except ImportError:
            pass
    if engine is None:
        # 엑셀 라이브러리가 없으면 시트별 CSV 로 저장 (pip install openpyxl 후 다시 실행하면 엑셀로 저장됨)
        csv_dir = os.path.splitext(out)[0] + "_csv"
        os.makedirs(csv_dir, exist_ok=True)
        for name, df in sheets.items():
            df.to_csv(os.path.join(csv_dir, f"{name}.csv"), index=False, encoding="utf-8-sig")
        print(f"[알림] openpyxl/xlsxwriter 가 없어 CSV 로 저장했습니다: {csv_dir}")
        return
    with pd.ExcelWriter(out, engine=engine) as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            if engine == "openpyxl":
                ws = xw.sheets[name]
                ws.freeze_panes = "A2"
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 50)
    print(f"저장: {out}  (실행 {len(df_runs)}건, 성공 {len(ok)}건)")


if __name__ == "__main__":
    main()
