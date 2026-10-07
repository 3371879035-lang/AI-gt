from __future__ import annotations
import os
os.environ.setdefault("PYTHONHASHSEED", "0")
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(k, "1")
from pathlib import Path
import concurrent.futures, hashlib, json, multiprocessing, os as _os, sys, time, traceback
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RECIPE_DIR = ROOT / "recipe"
OUT = ROOT / "nested"
TMP = ROOT / "tmp"
ALL_FEATURES = ["air_volume","cold_air_press","hot_air_press","oxygen","hot_air_temp","coal_rate","humidity","gas_rate","furnace_top_press","upper_press_diff","lower_press_diff","total_press_diff","air_press_ratio","furnace_top_temp_avg","air_speed","furnace_throat_temp","pig","all_quality","consumption","fuel_rate","coke_rate","spout_no"]
PARENT_SEEDS = [260927,260928,260931,260932,260933,260934]
ANCHOR_SEED = 260926
ALL_SEEDS = [ANCHOR_SEED] + PARENT_SEEDS
OUTER_SEED = 903
INNER_SEED_BASE = 1000


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_bytes(value) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_data():
    samples = pd.read_csv(DATA / "train_samples.csv")
    feats = pd.read_csv(DATA / "train_features.csv")
    df = samples.merge(feats, on="sample_id", how="left", sort=False, validate="one_to_one")
    if len(df) != 2754:
        raise ValueError(f"expected 2754 rows, got {len(df)}")
    missing = [c for c in ALL_FEATURES + ["tap_iron", "tap_time_len"] if c not in df]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    x = df[ALL_FEATURES].to_numpy(dtype=float)
    y = df[["tap_iron", "tap_time_len"]].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("nonfinite/nonpositive training data")
    return x, y


def load_recipe():
    return json.loads((RECIPE_DIR / "recipe.json").read_text(encoding="utf-8"))


def fit_task(args):
    """Fit one frozen-recipe expert on explicitly supplied global row indices."""
    tag, seed, fit_idx, eval_idx = args
    # Re-import in each spawned worker to avoid global mutable state.
    import importlib.util
    spec = importlib.util.spec_from_file_location("frozen_distribution_nested", RECIPE_DIR / "distribution.py")
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    x, y = load_data()
    recipe = load_recipe()
    fit_idx = np.asarray(fit_idx, dtype=np.int64)
    eval_idx = np.asarray(eval_idx, dtype=np.int64)
    pred, meta = D.fit_predict(recipe, x[fit_idx], y[fit_idx], x[eval_idx], seed=int(seed), feature_names=ALL_FEATURES)
    time_pred = np.asarray(pred[:, 1], dtype=float)
    if not np.isfinite(time_pred).all() or (time_pred <= 0).any():
        raise FloatingPointError(f"invalid time prediction in {tag}")
    rec = {
        "tag": str(tag), "seed": int(seed),
        "fit_rows": int(len(fit_idx)), "eval_rows": int(len(eval_idx)),
        "fit_index_sha256": sha_bytes(fit_idx), "eval_index_sha256": sha_bytes(eval_idx),
        "prediction_sha256": sha_bytes(time_pred),
        "selected_epochs": int(meta.get("selected_epochs", -1)),
        "actual_epochs": int(meta.get("actual_epochs", -1)),
        "training_data_sha256": str(meta.get("training_data_sha256", "")),
        "inner_indices_sha256": str(meta.get("inner_indices_sha256", "")),
        "evaluation_labels_used": bool(meta.get("evaluation_labels_used", True)),
        "evaluation_features_used_for_fitting": bool(meta.get("evaluation_features_used_for_fitting", True)),
        "runtime_seconds": float(meta.get("runtime_seconds", 0.0)),
    }
    if rec["evaluation_labels_used"] or rec["evaluation_features_used_for_fitting"]:
        raise RuntimeError(f"fit leakage metadata in {tag}: {rec}")
    rec.update(curve=meta.get("curve", []), inner_curve=meta.get("inner", {}).get("curve", []),
               inner_selected_epochs=meta.get("inner", {}).get("selected_epochs"),
               final_model_state_sha256=meta.get("model_state_sha256"),
               train_predictions_sha256=sha_bytes(meta["train_predictions"]))
    task_dir=ROOT/"expert_receipts"/str(tag)
    task_dir.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(task_dir/"arrays.npz", fit_idx=fit_idx, eval_idx=eval_idx,
        eval_time=time_pred, train_predictions=meta["train_predictions"])
    (task_dir/"receipt.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    return str(tag), time_pred, rec


def dynamic_workers():
    try:
        import psutil
        cpu = int(psutil.cpu_count(logical=True) or 1)
        avail_gb = float(psutil.virtual_memory().available) / (1024 ** 3)
    except Exception:
        cpu, avail_gb = int(_os.cpu_count() or 1), 4.0
    # Each torch worker is forced to one thread. RAM is the limiting resource;
    # 12 is only a safety ceiling and the actual count is computed at runtime.
    workers = max(1, min(cpu, int(max(1.0, avail_gb // 1.5)), 12))
    return workers, cpu, avail_gb


def protocol(n):
    outer = []
    kf = KFold(n_splits=3, shuffle=True, random_state=OUTER_SEED)
    for outer_id, (tr, va) in enumerate(kf.split(np.arange(n))):
        tr = np.asarray(tr, dtype=np.int64); va = np.asarray(va, dtype=np.int64)
        inner = []
        ikf = KFold(n_splits=3, shuffle=True, random_state=INNER_SEED_BASE + outer_id)
        for inner_id, (itr_local, iva_local) in enumerate(ikf.split(np.arange(len(tr)))):
            itr_local = np.asarray(itr_local, dtype=np.int64); iva_local = np.asarray(iva_local, dtype=np.int64)
            inner.append({
                "inner_id": inner_id,
                "train_local": itr_local,
                "valid_local": iva_local,
                "train_global": tr[itr_local],
                "valid_global": tr[iva_local],
            })
        outer.append({"outer_id": outer_id, "train_global": tr, "valid_global": va, "inner": inner})
    return outer


def run_outer(spec, workers, run_log):
    oid = int(spec["outer_id"]); outer_tr = spec["train_global"]; outer_va = spec["valid_global"]
    ntr = len(outer_tr)
    inner_ids = np.full(ntr, -1, dtype=np.int8)
    anchor_inner = np.full(ntr, np.nan, dtype=float)
    member_inner = np.full((ntr, len(PARENT_SEEDS)), np.nan, dtype=float)
    task_specs = []
    for inner in spec["inner"]:
        iid = int(inner["inner_id"]); inner_ids[inner["valid_local"]] = iid
        fit_idx = inner["train_global"]; eval_idx = inner["valid_global"]
        for seed in ALL_SEEDS:
            task_specs.append((f"outer{oid}_inner{iid}_seed{seed}", seed, fit_idx, eval_idx))
    # Outer refit uses all outer-train rows and predicts outer valid.
    for seed in ALL_SEEDS:
        task_specs.append((f"outer{oid}_valid_seed{seed}", seed, outer_tr, outer_va))
    receipts = []
    result_map = {}
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        futures = [ex.submit(fit_task, a) for a in task_specs]
        for fut in concurrent.futures.as_completed(futures):
            tag, pred, rec = fut.result()
            result_map[tag] = pred
            receipts.append(rec)
            run_log.write(f"DONE {tag} rows={len(pred)}\n")
            run_log.flush()
    # Assemble inner OOF in outer-train local order.
    for inner in spec["inner"]:
        iid = int(inner["inner_id"]); valid_local = inner["valid_local"]
        vals = {seed: result_map[f"outer{oid}_inner{iid}_seed{seed}"] for seed in ALL_SEEDS}
        anchor_inner[valid_local] = vals[ANCHOR_SEED]
        for j, seed in enumerate(PARENT_SEEDS):
            member_inner[valid_local, j] = vals[seed]
    if np.any(inner_ids < 0) or not np.isfinite(anchor_inner).all() or not np.isfinite(member_inner).all():
        raise ValueError(f"incomplete inner OOF for outer{oid}")
    anchor_outer = np.asarray(result_map, dtype=object) if False else np.column_stack([result_map[f"outer{oid}_valid_seed{ANCHOR_SEED}"]])[..., 0]
    member_outer = np.column_stack([result_map[f"outer{oid}_valid_seed{s}"] for s in PARENT_SEEDS])
    mdv2_inner = 2.0 * anchor_inner - 0.5 * (member_inner[:, 0] + member_inner[:, 1])
    parent_inner = 0.5 * mdv2_inner + 0.5 * np.mean(member_inner, axis=1)
    mdv2_outer = 2.0 * anchor_outer - 0.5 * (member_outer[:, 0] + member_outer[:, 1])
    parent_outer = 0.5 * mdv2_outer + 0.5 * np.mean(member_outer, axis=1)
    if not all(np.isfinite(a).all() and (a > 0).all() for a in (anchor_inner, member_inner, mdv2_inner, parent_inner, anchor_outer, member_outer, mdv2_outer, parent_outer)):
        raise ValueError(f"nonpositive/nonfinite assembled nested outputs outer{oid}")
    fold_dir = OUT / f"fold{oid}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    npz_path = fold_dir / "data.npz"
    np.savez_compressed(npz_path,
        outer_train_idx=outer_tr,
        outer_valid_idx=outer_va,
        inner_fold_ids=inner_ids,
        parent_time_inner_oof=parent_inner,
        member_time_inner_oof=member_inner,
        anchor_time_inner_oof=anchor_inner,
        parent_time_outer_valid=parent_outer,
        member_time_outer_valid=member_outer,
        anchor_time_outer_valid=anchor_outer,
        parent_iron_outer_valid=np.full(len(outer_va), np.nan, dtype=float),
    )
    receipt = {
        "outer_id": oid, "outer_train_rows": int(len(outer_tr)), "outer_valid_rows": int(len(outer_va)),
        "outer_train_index_sha256": sha_bytes(outer_tr), "outer_valid_index_sha256": sha_bytes(outer_va),
        "inner_fold_ids_sha256": sha_bytes(inner_ids),
        "expert_fit_receipts": sorted(receipts,key=lambda r:r["tag"]),
        "inner": [], "outer_member_fit_index_sha256": sha_bytes(outer_tr),
        "npz": str(npz_path.relative_to(ROOT)), "npz_sha256": sha_file(npz_path),
        "parent_time_inner_oof_sha256": sha_bytes(parent_inner), "parent_time_outer_valid_sha256": sha_bytes(parent_outer),
        "member_time_inner_oof_sha256": sha_bytes(member_inner), "member_time_outer_valid_sha256": sha_bytes(member_outer),
        "anchor_time_inner_oof_sha256": sha_bytes(anchor_inner), "anchor_time_outer_valid_sha256": sha_bytes(anchor_outer),
        "iron_placeholder": "NaN; intentional Time-only nested research artifact; never use in combined score or package",
        "evaluation_labels_used": False,
        "runtime_seconds": time.time() - t0,
    }
    for inner in spec["inner"]:
        receipt["inner"].append({
            "inner_id": int(inner["inner_id"]),
            "train_rows": int(len(inner["train_global"])), "valid_rows": int(len(inner["valid_global"])),
            "train_global_index_sha256": sha_bytes(inner["train_global"]),
            "valid_global_index_sha256": sha_bytes(inner["valid_global"]),
            "member_fit_index_sha256": {str(s): sha_bytes(inner["train_global"]) for s in ALL_SEEDS},
        })
    (fold_dir / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main():
    if OUT.exists():
        raise FileExistsError(f"output exists: {OUT}")
    OUT.mkdir(parents=True); TMP.mkdir(parents=True, exist_ok=True)
    workers, cpu, avail_gb = dynamic_workers()
    run_log_path = ROOT / "build.log"
    with run_log_path.open("w", encoding="utf-8") as run_log:
        run_log.write(json.dumps({"started_at": time.time(), "workers": workers, "logical_cpu": cpu, "available_ram_gb": avail_gb, "python": sys.executable}, ensure_ascii=False) + "\n")
        x, y = load_data(); specs = protocol(len(x)); started = time.time(); receipts = []
        for spec in specs:
            run_log.write(f"START_OUTER {spec['outer_id']} train={len(spec['train_global'])} valid={len(spec['valid_global'])}\n"); run_log.flush()
            rec = run_outer(spec, workers, run_log); receipts.append(rec)
            print("OUTER_DONE", rec["outer_id"], json.dumps({"npz":rec["npz"],"sha256":rec["npz_sha256"]}), flush=True)
        protocol_doc = {
            "n": int(len(x)), "n_splits": 3, "shuffle": True, "outer_random_state": OUTER_SEED,
            "inner_random_states": [INNER_SEED_BASE + j for j in range(3)],
            "folds": [{"outer_id": int(s["outer_id"]), "outer_train": s["train_global"].tolist(), "outer_valid": s["valid_global"].tolist(), "inner": [{"inner_id": int(i["inner_id"]), "train_global": i["train_global"].tolist(), "valid_global": i["valid_global"].tolist()} for i in s["inner"]]} for s in specs],
        }
        (ROOT / "protocol.json").write_text(json.dumps(protocol_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (ROOT / "run_receipts.json").write_text(json.dumps(receipts, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        artifact_paths = []
        for p in sorted(ROOT.rglob("*")):
            if p.is_file() and p.name not in {"manifest.json", "build.log", "build.err.log"}:
                artifact_paths.append(p)
        manifest = {
            "snapshot_id": "research_parent_nested_20260930_1_cold_replay",
            "status": "READY_NESTED_RESEARCH_PARENT",
            "research_parent_name": "T2_6seed_ProductTime_nested_reconstructed_proxy",
            "parent": "T2_6seed_ProductTime",
            "rows": int(len(x)),
            "outer_protocol": "KFold(n_splits=3, shuffle=True, random_state=903)",
            "inner_protocol": "per outer fold KFold(n_splits=3, shuffle=True, random_state=1000+outer_id)",
            "folds": ["fold0", "fold1", "fold2"],
            "fold_npz_schema": ["outer_train_idx", "outer_valid_idx", "inner_fold_ids", "parent_time_inner_oof", "member_time_inner_oof", "anchor_time_inner_oof", "parent_time_outer_valid", "member_time_outer_valid", "anchor_time_outer_valid", "parent_iron_outer_valid"],
            "member_seeds": PARENT_SEEDS, "anchor_seed": ANCHOR_SEED,
            "formula": "mdv2_time=2*anchor_time-0.5*(seed260927+seed260928); parent_time=0.5*mdv2_time+0.5*mean(six parent expert times)",
            "proxy_parent": True,
            "proxy_notes": "This is a fold-local reconstructed research proxy. Anchor seed 260926 and the MDV2 algebraic formula are not asserted to reproduce an exact historical MDV2 deployment recipe.",
            "test_labels_used": False, "official_score_read": False, "shared_pool_read": False, "rl": False,
            "iron_not_required_time_only": True,
            "parent_iron_outer_valid_policy": "NaN placeholder only; Time-only candidate evaluators must exclude it from combined score and packaging",
            "runtime_controls": {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "worker_processes": workers, "logical_cpu": cpu, "available_ram_gb": avail_gb},
            "recipe_sha256": {str(p.relative_to(ROOT)): sha_file(p) for p in sorted(RECIPE_DIR.rglob("*")) if p.is_file()},
            "source_data_sha256": {str(p.relative_to(ROOT)): sha_file(p) for p in sorted(DATA.rglob("*")) if p.is_file()},
            "artifacts": {}, "fold_receipts": receipts,
            "started_seconds": started, "runtime_seconds": time.time() - started,
            "cold_replay": {"status": "NOT_RUN", "note": "Independent repeat of first snapshot; array equality report generated separately after completion."},
        }
        manifest["artifacts"] = {str(p.relative_to(ROOT)): sha_file(p) for p in sorted(ROOT.rglob("*")) if p.is_file() and p.name != "manifest.json" and p.suffix not in {".log", ".pyc"} and "__pycache__" not in p.parts}
        (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("READY", json.dumps({"status": manifest["status"], "snapshot": manifest["snapshot_id"], "workers": workers, "runtime_seconds": manifest["runtime_seconds"]}, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    multiprocessing.freeze_support(); main()
