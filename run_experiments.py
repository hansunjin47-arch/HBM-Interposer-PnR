"""
run_experiments.py - 케이스 x 시드 x 파라미터 설정으로 배치 -> 라우팅 -> 지표 계산을 자동 실행합니다.

예시
  # Case 2~5, 시드 1~3, 졸업논문 설정 (기본)
  python run_experiments.py --cases 2 3 4 5 --seeds 1-3 --tag base

  # 턴 패널티 스윕 (R1-2)
  python run_experiments.py --cases 2 3 4 5 --seeds 1-3 --tag tp1  --set route.T_PENALTY=1
  python run_experiments.py --cases 2 3 4 5 --seeds 1-3 --tag tp5  --set route.T_PENALTY=5

  # Case 1, 시드 1~10, 최종 본 실행 (시간 측정용이므로 --jobs 1 권장)
  python run_experiments.py --cases 1 --seeds 1-10 --tag final --timeout-hours 8

  # 결과 엑셀 만들기
  python collect_results.py

--set 형식
  place.<CSV 이름>=값          배치 파라미터 CSV (예: place.skew_ratio_g1=1.04, place.iteration=3000)
  place_setting.<변수>=값      배치 new_setting.py 전역 변수
  route.<변수>=값              라우팅 setting.py 전역 변수 (예: route.T_PENALTY=5, route.DETOUR=20,
                               route.MIRP_MAX_ITER=1500, route.MIRP_STOP=100, route.N_RR=10)

결과는 runs/<tag>/case<번호>_seed<시드>/ 에 저장됩니다.
  status.json, metrics.json, signals_metrics.csv, timing_*.json, lns_summary_*.json, lns_trace_*.csv,
  placement.log, routing.log, 그리고 실행에 쓴 코드 사본(placement/, routing/)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
COPY_IGNORE = shutil.ignore_patterns("__pycache__", "pkl", "Plotting", "OutputFiles", "*.png",
                                     "new_result_data_*.csv", ".vscode", "*.zip", "*_test.txt")


def parse_seeds(items):
    seeds = []
    for it in items:
        if "-" in it:
            a, b = it.split("-")
            seeds += list(range(int(a), int(b) + 1))
        else:
            seeds.append(int(it))
    return seeds


def parse_value(v):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def load_config(case, profile):
    name = "case1.json" if case == 1 else f"case2-5_{profile}.json"
    with open(os.path.join(ROOT, "configs", name), encoding="utf-8") as f:
        return json.load(f)


def edit_csv_params(path, updates, name_col="name", value_col="value"):
    df = pd.read_csv(path, encoding="cp949", dtype=str, keep_default_na=False)
    for k, v in updates.items():
        mask = df[name_col] == k
        if not mask.any():
            raise KeyError(f"'{k}' 가 {os.path.basename(path)} 에 없습니다.")
        df.loc[mask, value_col] = str(v)
    df.to_csv(path, index=False, encoding="cp949")


LOG_FILE = os.path.join(ROOT, "실행기록.txt")
PROGRESS = {"done": 0, "total": 0, "t0": time.time(), "run_secs": []}


def say(msg):
    """창에 출력하고 실행기록.txt 에도 남깁니다."""
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}"
    print("\r" + " " * 79 + "\r" + line, flush=True)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def fit_width(text, width):
    """한글(2칸)을 고려해 화면 width 칸에 맞게 자르고 남는 칸은 공백으로 채웁니다 (줄바꿈 방지)."""
    import unicodedata
    out, w = "", 0
    for ch in text:
        cw = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if w + cw > width:
            break
        out += ch
        w += cw
    return out + " " * (width - w)


def fmt_sec(s):
    s = int(s)
    return f"{s // 3600}시간 {s % 3600 // 60:02d}분" if s >= 3600 else f"{s // 60}분 {s % 60:02d}초"


def run_step(cmd, cwd, env, log_path, timeout_s, label="", progress_file=None):
    t0 = time.time()
    if progress_file and os.path.exists(progress_file):
        os.remove(progress_file)  # 이전 실행의 진행 표시가 남지 않도록
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        while True:
            try:
                rc = p.wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                el = time.time() - t0
                if el > timeout_s:
                    p.kill()
                    p.wait()
                    return "timeout", None, el
                cur = ""
                if progress_file and os.path.exists(progress_file):
                    try:
                        with open(progress_file, encoding="utf-8") as f:
                            cur = f.read().strip()
                    except OSError:
                        pass
                d, t = PROGRESS["done"], PROGRESS["total"]
                line = fit_width(f"  [{d + 1}/{t}] {label} | 경과 {fmt_sec(el)} | {cur}", 78)
                print("\r" + line, end="", flush=True)
        return ("ok" if rc == 0 else "error"), rc, time.time() - t0


def run_one(case, seed, args, overrides):
    cfg = load_config(case, args.profile)
    run_dir = os.path.join(ROOT, "runs", args.tag, f"case{case}_seed{seed}")
    status_path = os.path.join(run_dir, "status.json")
    if args.skip_existing and os.path.exists(status_path):
        with open(status_path, encoding="utf-8") as f:
            if json.load(f).get("status") == "ok":
                say(f"[건너뜀] {args.tag} case{case} seed{seed} (이미 성공)")
                return
    pl_dir = os.path.join(run_dir, "placement")
    rt_dir = os.path.join(run_dir, "routing")
    version = f"{args.tag}_c{case}_s{seed}"
    # --reuse-placement: 배치는 성공했고 라우팅만 실패한 실행이면 배치 결과를 그대로 쓰고 라우팅만 다시 실행
    prev_placement = None
    if args.reuse_placement and os.path.exists(status_path):
        with open(status_path, encoding="utf-8") as f:
            prev = json.load(f)
        if (prev.get("placement") or {}).get("status") == "ok" and \
                os.path.exists(os.path.join(pl_dir, f"new_result_data_s5_ver{version}.csv")):
            prev_placement = prev["placement"]
    # --placement-from TAG: 다른 실험(TAG)의 같은 케이스·시드 배치 결과를 복사해 라우팅만 실행 (라우팅 파라미터 민감도용)
    if args.placement_from and not prev_placement:
        src_dir = os.path.join(ROOT, "runs", args.placement_from, f"case{case}_seed{seed}")
        src_ver = f"{args.placement_from}_c{case}_s{seed}"
        src_csv = os.path.join(src_dir, "placement", f"new_result_data_s5_ver{src_ver}.csv")
        src_st = {}
        if os.path.exists(os.path.join(src_dir, "status.json")):
            with open(os.path.join(src_dir, "status.json"), encoding="utf-8") as f:
                src_st = json.load(f)
        if (src_st.get("placement") or {}).get("status") == "ok" and os.path.exists(src_csv):
            if os.path.exists(run_dir):
                shutil.rmtree(run_dir)
            shutil.copytree(os.path.join(src_dir, "placement"), pl_dir,
                            ignore=shutil.ignore_patterns("Plotting", "__pycache__"))
            os.replace(os.path.join(pl_dir, f"new_result_data_s5_ver{src_ver}.csv"),
                       os.path.join(pl_dir, f"new_result_data_s5_ver{version}.csv"))
            for f in ("timing_placement.json", "lns_summary_placement.json", "lns_trace_placement.csv", "placement.log"):
                if os.path.exists(os.path.join(src_dir, f)):
                    shutil.copy(os.path.join(src_dir, f), run_dir)
            prev_placement = {**src_st["placement"], "copied_from": args.placement_from}
        else:
            say(f"[알림] {args.placement_from} 의 case{case} seed{seed} 배치 결과가 없어 배치부터 실행합니다.")
    if prev_placement:
        say(f"[배치 재사용] {version}")
        for f in os.listdir(run_dir):
            if f.startswith(("timing_routing", "lns_summary_routing", "lns_trace_routing", "timing_metrics",
                             "lns_summary_metrics", "lns_trace_metrics", "metrics", "signals_metrics", "routing.log")):
                os.remove(os.path.join(run_dir, f))
        shutil.rmtree(rt_dir, ignore_errors=True)
    else:
        if os.path.exists(run_dir):
            shutil.rmtree(run_dir)
        shutil.copytree(os.path.join(ROOT, cfg["placement_dir"]), pl_dir, ignore=COPY_IGNORE)
    shutil.copytree(os.path.join(ROOT, cfg["routing_dir"]), rt_dir, ignore=COPY_IGNORE)
    for d in ("pkl", "Plotting", "OutputFiles"):
        os.makedirs(os.path.join(rt_dir, d), exist_ok=True)
        os.makedirs(os.path.join(pl_dir, d), exist_ok=True)
    for d in (pl_dir, rt_dir):
        shutil.copy(os.path.join(ROOT, "common", "xp.py"), d)
    shutil.copy(os.path.join(ROOT, "common", "xp_metrics.py"), rt_dir)

    place = dict(cfg.get("place", {}))
    place.update(overrides.get("place", {}))
    place["version"] = version
    if not prev_placement:
        edit_csv_params(os.path.join(pl_dir, cfg["placement_params_csv"]), place)

    xp_over = {
        "place_setting": {**cfg.get("place_setting", {}), **overrides.get("place_setting", {})},
        "route": {**cfg.get("route", {}), **overrides.get("route", {})},
    }
    env = dict(os.environ)
    env.update({
        "HBM_SEED": str(seed),
        "HBM_OVERRIDES": json.dumps(xp_over),
        "HBM_OUT_DIR": run_dir,
        "HBM_NO_PLOT": "0" if args.keep_plots else "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    if args.threads:
        env["NUMBA_NUM_THREADS"] = str(args.threads)
        env["HBM_GRB_THREADS"] = str(args.threads)
    if cfg.get("testcase"):
        env["HBM_TESTCASE"] = cfg["testcase"][str(case)]

    meta = {"tag": args.tag, "case": case, "seed": seed, "profile": args.profile if case != 1 else "case1",
            "place_params": place, "xp_overrides": xp_over, "threads": args.threads or "default",
            "python": sys.version.split()[0], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    status = {"status": "running", **meta}
    if prev_placement:
        status["placement"] = {**prev_placement, "reused": True}  # 중간에 창을 닫아도 다음 실행에서 다시 재사용되도록
    timeout_s = args.timeout_hours * 3600

    def save_status():
        with open(status_path, "w", encoding="utf-8") as f:
            json.dump(status, f, ensure_ascii=False, indent=1)

    save_status()
    say(f"[시작 {PROGRESS['done'] + 1}/{PROGRESS['total']}] {version}")

    # 1) placement
    if prev_placement:
        st = "ok"
        status.update({"placement": {**prev_placement, "reused": True}})
    else:
        env_p = dict(env, HBM_STAGE="placement")
        st, rc, sec = run_step([args.python, cfg["placement_main"]], pl_dir, env_p,
                               os.path.join(run_dir, "placement.log"), timeout_s,
                               label=f"{version} 배치", progress_file=os.path.join(run_dir, "progress_placement.txt"))
        status.update({"placement": {"status": st, "returncode": rc, "wall_seconds": round(sec, 1)}})
    out_csv = os.path.join(pl_dir, f"new_result_data_s5_ver{version}.csv")
    if st != "ok" or not os.path.exists(out_csv):
        status["status"] = f"placement_{st}"
        save_status()
        say(f"[실패] {version}: 배치 {st} -> runs\\{args.tag}\\case{case}_seed{seed}\\placement.log 확인")
        return

    # 2) routing
    edit_csv_params(os.path.join(rt_dir, cfg["routing_params_csv"]),
                    {"version": version, "result_file_dir": out_csv})
    env_r = dict(env, HBM_STAGE="routing")
    st, rc, sec = run_step([args.python, cfg["routing_main"]], rt_dir, env_r,
                           os.path.join(run_dir, "routing.log"), max(60, timeout_s - status["placement"]["wall_seconds"]),
                           label=f"{version} 라우팅", progress_file=os.path.join(run_dir, "progress_routing.txt"))
    status.update({"routing": {"status": st, "returncode": rc, "wall_seconds": round(sec, 1)}})
    if st != "ok":
        status["status"] = f"routing_{st}"
        save_status()
        say(f"[실패] {version}: 라우팅 {st} -> runs\\{args.tag}\\case{case}_seed{seed}\\routing.log 확인")
        return

    # 3) metrics
    env_m = dict(env, HBM_STAGE="metrics")
    st, rc, sec = run_step([args.python, "xp_metrics.py", version, run_dir], rt_dir, env_m,
                           os.path.join(run_dir, "metrics.log"), 3600, label=f"{version} 지표 계산")
    status["status"] = "ok" if st == "ok" else f"metrics_{st}"
    status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_status()
    if not args.keep_run_files:
        # 용량 절약: 최종 pkl 과 결과 파일만 남기고 중간 산출물 정리
        for d in (os.path.join(rt_dir, "Plotting"), os.path.join(pl_dir, "Plotting")):
            shutil.rmtree(d, ignore_errors=True)
    say(f"[완료] {version}: {status['status']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="+", type=int, required=True, help="1 2 3 4 5")
    ap.add_argument("--seeds", nargs="+", default=["1"], help="예: 1 2 3 또는 1-10")
    ap.add_argument("--tag", required=True, help="실험 이름 (runs/<tag>/ 폴더)")
    ap.add_argument("--profile", default="thesis", choices=["thesis", "code", "open"],
                    help="Case 2~5 파라미터 세트: thesis(졸업논문 값, 기본) / code(코드 폴더 현재 값) / open(PKG 배정을 연 배치, thesis 값)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.NAME=VALUE")
    ap.add_argument("--jobs", type=int, default=1, help="동시에 돌릴 실행 수 (시간 측정용은 1)")
    ap.add_argument("--threads", type=int, default=0, help="numba/Gurobi 스레드 수 (0=기본값)")
    ap.add_argument("--timeout-hours", type=float, default=6.0, help="한 실행의 최대 시간 (무한 루프 방지)")
    ap.add_argument("--keep-plots", action="store_true", help="그림 저장 (시간 측정에는 끄는 것을 권장)")
    ap.add_argument("--keep-run-files", action="store_true")
    ap.add_argument("--skip-existing", action="store_true", help="이미 성공한 실행은 건너뜀 (중단 후 재시작용)")
    ap.add_argument("--reuse-placement", action="store_true",
                    help="배치는 성공하고 라우팅만 실패한 실행은 배치 결과를 재사용해 라우팅부터 다시 실행")
    ap.add_argument("--placement-from", default=None, metavar="TAG",
                    help="다른 실험(TAG)의 같은 케이스·시드 배치 결과를 복사해 라우팅만 실행")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    overrides = {"place": {}, "place_setting": {}, "route": {}}
    for item in args.set:
        key, val = item.split("=", 1)
        sec, name = key.split(".", 1)
        if sec not in overrides:
            raise SystemExit(f"--set 섹션은 place / place_setting / route 중 하나여야 합니다: {item}")
        overrides[sec][name] = parse_value(val)

    jobs = [(c, s) for c in args.cases for s in parse_seeds(args.seeds)]
    say(f"=== {args.tag}: {len(jobs)}개 실행 (설정 {args.profile}, 덮어쓰기 {overrides}) ===")
    PROGRESS["total"] = len(jobs)

    def one(cs):
        t = time.time()
        try:
            run_one(cs[0], cs[1], args, overrides)
        except Exception as e:  # 한 실행의 예외가 전체를 멈추지 않도록
            say(f"[실패] {args.tag} case{cs[0]} seed{cs[1]}: 실행기 오류 {e!r}")
        PROGRESS["done"] += 1
        PROGRESS["run_secs"].append(time.time() - t)
        left = PROGRESS["total"] - PROGRESS["done"]
        if left:
            avg = sum(PROGRESS["run_secs"]) / len(PROGRESS["run_secs"])
            say(f"    진행 {PROGRESS['done']}/{PROGRESS['total']} | 이 묶음 남은 예상 시간 약 {fmt_sec(avg * left / max(1, args.jobs))}")

    if args.jobs <= 1:
        for cs in jobs:
            one(cs)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            list(ex.map(one, jobs))
    say(f"=== {args.tag}: 끝 ({fmt_sec(time.time() - PROGRESS['t0'])}) ===")


if __name__ == "__main__":
    main()
