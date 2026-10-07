# -*- coding: utf-8 -*-
"""批量从零重训全部时间专家（141 个 cfgpool/xpool + 40 个 poolT），并与随包冻结预测逐行比对。

用法:
  python retrain_all_experts.py [--data-dir ../../官方数据目录] [--work ../../_retrain_all] [--workers 16] [--limit N]

输出:
  <work>/<family>_<variant>_<seed>.npy     每个专家的 322 行时间预测
  <work>/RETRAIN_REPORT.json               逐专家 max|Δ|、是否逐位一致、耗时、总结论
"""
import argparse, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MAT = HERE.parents[2]                      # 作品根目录
TIME = MAT / "AIC-2026-53177580-模型文件与运行环境" / "time"

def tasks_from_manifest():
    keys = json.loads((TIME / "expert_keys.json").read_text(encoding="utf-8"))
    out = []
    for i, (family, variant, seed) in enumerate(keys):
        out.append(dict(idx=i, family=family, variant=variant, seed=int(seed)))
    for s in range(500001, 500041):
        out.append(dict(idx=None, family="poolT", variant=None, seed=s))
    return out

def run_one(t, data_dir, work, py):
    stem = "%s_%s_%s" % (t["family"], t["variant"] or "base", t["seed"])
    out = work / (stem + ".npy")
    if not out.exists():
        cmd = [py, str(HERE / "train_time_expert.py"), "--data-dir", str(data_dir),
               "--family", t["family"], "--seed", str(t["seed"]), "--out", str(out)]
        if t["variant"]:
            cmd += ["--variant", t["variant"]]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            return {**t, "ok": False, "error": (r.stderr or r.stdout)[-300:]}
        t["seconds"] = round(time.time() - t0, 1)
    return {**t, "ok": True, "out": str(out)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=MAT.parent / "官方数据")
    ap.add_argument("--work", type=Path, default=MAT / "_retrain_all")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个（调试用）")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    tasks = tasks_from_manifest()
    if a.limit:
        tasks = tasks[:a.limit]
    print("待重训专家数:", len(tasks))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(lambda t: run_one(t, a.data_dir, a.work, py), tasks))
    print("全部训练完成，用时 %.0f 秒" % (time.time() - t0))

    with np.load(TIME / "experts_full_time.npz") as z:
        mat = z["pool"]
    rows, ok_cnt, ident_cnt = [], 0, 0
    for r in results:
        if not r.get("ok"):
            rows.append({**r, "identical": False, "max_abs_diff": None}); continue
        pred = np.load(r["out"])
        if r["family"] == "poolT":
            ref = np.load(TIME / "poolT" / ("t_%d.npy" % r["seed"]))
            ref_name = "poolT/t_%d.npy" % r["seed"]
        else:
            ref = mat[r["idx"]]
            ref_name = "experts_full_time.npz row %d" % r["idx"]
        d = float(np.abs(pred - ref).max())
        ident = bool(np.array_equal(pred, ref))
        ok_cnt += 1; ident_cnt += int(ident)
        rows.append({"family": r["family"], "variant": r["variant"], "seed": r["seed"],
                     "ref": ref_name, "max_abs_diff": d, "identical": ident,
                     "seconds": r.get("seconds"), "out": r["out"]})
    worst = sorted([x for x in rows if x["max_abs_diff"] is not None],
                   key=lambda x: -x["max_abs_diff"])[:5]
    rep = {"total": len(rows), "finished": ok_cnt, "identical": ident_cnt,
           "all_identical": ident_cnt == len(rows),
           "max_abs_diff_overall": max([x["max_abs_diff"] for x in rows if x["max_abs_diff"] is not None] or [None]),
           "worst5": worst, "seconds_total": round(time.time() - t0, 1), "rows": rows}
    (a.work / "RETRAIN_REPORT.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("total", "finished", "identical", "all_identical",
                                          "max_abs_diff_overall", "seconds_total")}, ensure_ascii=False))
    for w in worst:
        print("  worst:", w["family"], w["variant"], w["seed"], "max|Δ|=%.3g" % w["max_abs_diff"])

if __name__ == "__main__":
    main()