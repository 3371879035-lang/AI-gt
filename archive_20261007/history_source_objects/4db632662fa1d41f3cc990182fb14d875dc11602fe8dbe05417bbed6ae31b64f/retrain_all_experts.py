# -*- coding: utf-8 -*-
"""批量从零重训全部时间专家（141 个 cfgpool/xpool + 40 个 poolT），并与随包冻结预测逐行比对。

用法:
  python retrain_all_experts.py [--data-dir ../../官方数据目录] [--work ../../_retrain_all] [--workers 16] [--limit N]

输出:
  <work>/<family>_<variant>_<seed>.npy     每个专家的 322 行时间预测
  <work>/RETRAIN_REPORT.json               逐专家 max|Δ|、是否逐位一致、耗时、总结论
"""
import argparse, hashlib, json, subprocess, sys, time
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

def run_one(t, data_dir, work, py, model_dir=None):
    stem = "%s_%s_%s" % (t["family"], t["variant"] or "base", t["seed"])
    out = work / (stem + ".npy")
    model_out = None if model_dir is None else model_dir / (stem + ".pt")
    if not out.exists() or (model_out is not None and not model_out.exists()):
        cmd = [py, str(HERE / "train_time_expert.py"), "--data-dir", str(data_dir),
               "--family", t["family"], "--seed", str(t["seed"]), "--out", str(out)]
        if t["variant"]:
            cmd += ["--variant", t["variant"]]
        if model_out is not None:
            cmd += ["--model-out", str(model_out)]
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            return {**t, "ok": False, "error": (r.stderr or r.stdout)[-300:]}
        t["seconds"] = round(time.time() - t0, 1)
    return {**t, "ok": True, "out": str(out),
            **({"model_out": str(model_out)} if model_out is not None else {})}

def build_model_manifest(tasks, model_dir, data_dir):
    # No fit or prediction-cache inputs: inspect the exported states and bind
    # their exact recipe, provenance and source to the declared member order.
    import distribution_x as D
    from train_time_expert import data_hashes, expert_recipe
    csv_hashes = data_hashes(data_dir)
    sources = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
               for name in ("distribution_x.py", "data_io.py", "train_time_expert.py", "recipe.json")}
    entries = []
    for t in tasks:
        name = "%s_%s_%s.pt" % (t["family"], t["variant"] or "base", t["seed"])
        path = model_dir / name
        _, c = D.load_checkpoint(path)
        expected = D.validate_recipe(expert_recipe(t["family"], t["variant"]))
        art = c["training_artifact"]
        if c["recipe"] != expected or c["seed"] != t["seed"]:
            raise ValueError("Exported recipe/seed differs: " + name)
        if any(art.get(k) != t[k] for k in ("family", "variant", "seed")):
            raise ValueError("Exported member identity differs: " + name)
        if art.get("official_csv_sha256") != csv_hashes or art.get("source_files_sha256") != sources:
            raise ValueError("Exported training-data/source provenance differs: " + name)
        entries.append({"family": t["family"], "variant": t["variant"], "seed": t["seed"],
                        "checkpoint": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "recipe": c["recipe"], "selected_epochs": c["selected_epochs"],
                        "active_target_indices": c["active_target_indices"],
                        "input_feature_names": c["input_feature_names"],
                        "network_feature_names": c["network_feature_names"],
                        "source_sha256": c["source_sha256"],
                        "training_data_sha256": c["training_metadata"]["training_data_sha256"],
                        "fitted_state_sha256": c["training_metadata"]["fitted_state_sha256"]})
    return {"format": "aic_time_expert_manifest_v1", "format_version": 1,
            "member_count": len(entries), "complete_181": len(entries) == 181,
            "source_files_sha256": sources, "official_csv_sha256": csv_hashes,
            "checkpoint_paths_relative_to_manifest": True,
            "prediction_cache_is_not_model_parameters": True, "test_labels_used": False,
            "entries": entries}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=MAT.parent / "官方数据")
    ap.add_argument("--work", type=Path, default=MAT / "_retrain_all")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个（调试用）")
    ap.add_argument("--model-dir", type=Path, default=None,
                    help="可选：导出全部独立专家 .pt 和 MODEL_MANIFEST.json")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    if a.workers < 1 or a.limit < 0:
        raise SystemExit("workers must be positive and limit nonnegative")
    if a.model_dir is not None:
        a.model_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    tasks = tasks_from_manifest()
    if a.limit:
        tasks = tasks[:a.limit]
    print("待重训专家数:", len(tasks))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(lambda t: run_one(t, a.data_dir, a.work, py, a.model_dir), tasks))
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
        if pred.shape != ref.shape or not np.isfinite(pred).all() or (pred <= 0).any():
            rows.append({**r, "identical": False, "max_abs_diff": None, "error": "Invalid prediction shape/values"})
            continue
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
    if a.model_dir is not None:
        try:
            if ident_cnt != len(tasks):
                raise ValueError("Training failed or frozen-reference comparison differed")
            manifest = build_model_manifest(tasks, a.model_dir, a.data_dir)
            manifest_path = a.model_dir / "MODEL_MANIFEST.json"
            tmp = manifest_path.with_name(manifest_path.name + ".tmp")
            tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(manifest_path)
            rep.update(model_manifest=str(manifest_path), model_count=len(manifest["entries"]),
                       all_models_valid=True)
        except Exception as e:
            rep.update(all_models_valid=False, model_export_error=str(e))
    (a.work / "RETRAIN_REPORT.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("total", "finished", "identical", "all_identical",
                                          "max_abs_diff_overall", "seconds_total")}, ensure_ascii=False))
    for w in worst:
        print("  worst:", w["family"], w["variant"], w["seed"], "max|Δ|=%.3g" % w["max_abs_diff"])
    return 0 if rep["all_identical"] and rep.get("all_models_valid", True) else 1

if __name__ == "__main__":
    raise SystemExit(main())
