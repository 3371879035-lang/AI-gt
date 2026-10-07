"""Independent source-frozen reproduction of Sep 29-30 local experiments.

This audit uses D:/AI+钢铁 only. It does not train a new candidate or inspect
competition test labels. Historical decision files are not used as evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
OLD = REPO / "research" / "overnight_20260929" / "pc_next"
SNAP = ROOT / "parent_replay"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def module(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup():
    if SNAP.exists():
        raise FileExistsError("Use the existing audit outputs; do not overwrite.")
    source = OLD / "snapshots" / "research_parent_nested_20260930_1"
    SNAP.mkdir()
    (ROOT / "source").mkdir()
    (SNAP / "data").mkdir()
    for name in ("train_samples.csv", "train_features.csv"):
        shutil.copy2(source / "data" / name, SNAP / "data" / name)
    shutil.copytree(source / "recipe", SNAP / "recipe", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(source / "build_nested_parent.py", SNAP / "build_nested_parent.py")
    paths = {
        "attention.py": OLD / "attention_pc_proxy_v2" / "run.py",
        "deep_time.py": OLD / "t2_deep_time_proxy" / "train.py",
        "target_reparam.py": OLD / "target_reparam_proxy_v2.py",
    }
    pinned = {}
    for name, p in paths.items():
        dest = ROOT / "source" / name
        shutil.copy2(p, dest)
        pinned[name] = {"source": str(p), "source_sha256": sha(p), "copy_sha256": sha(dest)}
    save(ROOT / "SOURCE_MANIFEST.json", {
        "python": sys.executable, "scope": str(REPO),
        "source_files": pinned,
        "parent_recipe": {str(p.relative_to(SNAP)): sha(p) for p in SNAP.rglob("*") if p.is_file()},
        "comparison": "fresh reconstructed proxy versus its own matched children; not historical T2",
        "fresh_training_plan": {"parent_expert_fits": 84, "deep_time_primary_fits": 18,
                                "target_primary_fits": 18, "attention_primary_fits": 24,
                                "attention_same_process_repeats": 24},
        "official_scores_not_used_by_training": True,
    })
    kit = REPO / "T2_repro_kit"
    m = module("audit_frozen_t2", kit / "predict.py")
    out = m.main(ROOT / "t2_frozen_result_reproduced.csv")
    save(ROOT / "T2_OUTPUT_REPLAY.json", {"reproduced_csv": str(out), "sha256": sha(out),
         "expected_sha256": "1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a",
         "exact_match": sha(out) == "1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a",
         "kind": "frozen prediction assembly only; not a model retraining or official reevaluation"})
    print("SETUP_READY", ROOT, flush=True)


def parent():
    subprocess.run([sys.executable, "-X", "utf8", "-B", str(SNAP / "build_nested_parent.py")], check=True)
    import numpy as np
    import pandas as pd
    old_snap = OLD / "snapshots" / "research_parent_nested_20260930_1"
    labels = pd.read_csv(SNAP / "data" / "train_samples.csv").tap_time_len.to_numpy(float)
    matches, folds = {}, []
    pred = np.empty(len(labels))
    for f in range(3):
        with np.load(SNAP / "nested" / f"fold{f}" / "data.npz", allow_pickle=False) as fresh, np.load(old_snap / "nested" / f"fold{f}" / "data.npz", allow_pickle=False) as old:
            matches[f"fold{f}"] = {k: bool(np.array_equal(fresh[k], old[k], equal_nan=True)) for k in fresh.files}
            ids = fresh["outer_valid_idx"]
            p = fresh["parent_time_outer_valid"]
            pred[ids] = p
            folds.append({"fold": f, "rows": len(ids), "parent_time_wmape": float(np.abs(labels[ids] - p).sum() / labels[ids].sum())})
    save(ROOT / "PARENT_REPLAY_CHECK.json", {"array_equal_by_fold_key": matches,
        "all_equal": all(all(x.values()) for x in matches.values()), "fold_metrics": folds,
        "pooled_time_wmape": float(np.abs(labels - pred).sum() / labels.sum()),
        "mean_fold_time_wmape": float(np.mean([r["parent_time_wmape"] for r in folds])),
        "parent_is_proxy_not_exact_T2": True})
    print("PARENT_ARRAYS_VERIFIED", flush=True)


def attention():
    import numpy as np
    m = module("audit_attention", ROOT / "source" / "attention.py")
    m.SNAP = SNAP
    m.OUT = ROOT / "attention_replay"
    m.OUT.mkdir()
    original_fit = m.fit_variant
    call_records = []
    def captured_fit(*args, **kwargs):
        result = original_fit(*args, **kwargs)
        tr, va, meta = result
        path = m.OUT / f"prediction_call{len(call_records):03d}.npz"
        np.savez_compressed(path, train=tr, valid=va)
        call_records.append({"prediction_file": path.name, "seed": meta["seed"],
                             "variant": meta["variant"], "valid_hash": m.sha256_arr(va)})
        print("ATTENTION_FIT", len(call_records), meta["variant"], meta["seed"], flush=True)
        return result
    m.fit_variant = captured_fit
    report = m.run_once("independent_process_audit_20260930")
    save(m.OUT / "report.json", report)
    save(m.OUT / "captured_predictions.json", call_records)
    print("ATTENTION_COMPLETE", json.dumps(report["variants"]), flush=True)


def deep():
    subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT / "source" / "deep_time.py"),
                    "--snapshot", str(SNAP), "--out", str(ROOT / "deep_time_replay")], check=True)


def target():
    # This runner requires the post-build sealed receipt schema. Preserve the
    # fresh builder's manifest and all original outputs, and seal a new copy.
    sealed = ROOT / "target_parent_sealed"
    if not sealed.exists():
        shutil.copytree(SNAP, sealed, ignore=shutil.ignore_patterns("tmp", "*.log", "__pycache__"))
        manifest_path = sealed / "manifest.json"
        raw = manifest_path.read_bytes()
        (sealed / "manifest_before_seal.json").write_bytes(raw)
        m = json.loads(raw)
        p = json.loads((sealed / "protocol.json").read_text(encoding="utf-8"))
        m["folds"] = [{"name": f"fold{f['outer_id']}", "path": f"nested/fold{f['outer_id']}/data.npz",
                       "inner_receipts": [{"inner_fold": q["inner_id"], "train_idx": q["train_global"],
                                           "valid_idx": q["valid_global"]} for q in f["inner"]]}
                      for f in p["folds"]]
        m["artifacts"] = {x.relative_to(sealed).as_posix(): sha(x) for x in sealed.rglob("*")
                          if x.is_file() and x.name not in ("manifest.json", "manifest_before_seal.json")}
        m["audit_seal_note"] = "Metadata schema adaptation only; all fitted arrays unchanged."
        save(manifest_path, m)
    subprocess.run([sys.executable, "-X", "utf8", "-B", str(ROOT / "source" / "target_reparam.py"),
                    "--snapshot", str(sealed), "--output", str(ROOT / "target_reparam_replay_sealed")], check=True)


def t2_experts():
    import concurrent.futures
    import numpy as np
    source = REPO / "T2_repro_kit" / "code"
    frozen = ROOT / "source" / "t2_experts"
    frozen.mkdir()
    out = ROOT / "t2_expert_retraining"
    out.mkdir()
    for name in ("train_one_seed.py", "distribution.py", "recipe.json"):
        shutil.copy2(source / name, frozen / name)
    paths = list(frozen.glob("*")) + [REPO / "repro_repo" / "work" / "v20y_final_20260926" / "core.py"]
    paths += list((REPO / "repro_repo" / "work" / "v20y_final_20260926" / "data").glob("*.csv"))
    save(out / "inputs.json", {str(p): sha(p) for p in paths})
    seeds = (260927, 260928, 260931, 260932, 260933, 260934)
    def one(seed):
        dest = out / f"pred_{seed}.npz"
        p = subprocess.run([sys.executable, "-X", "utf8", "-B", str(frozen / "train_one_seed.py"), str(seed), str(dest)], capture_output=True, text=True, encoding="utf-8")
        (out / f"seed_{seed}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
        p.check_returncode()
        with np.load(dest, allow_pickle=False) as z, np.load(REPO / "T2_repro_kit" / "experts" / f"pred_{seed}.npz", allow_pickle=False) as old:
            fresh_time = z["pred"][:, 1]
            old_time = old["pred"][:, 1]
            delta = fresh_time - old_time
            record = {"seed": seed, "selected_epochs": int(z["selected_epochs"]),
                      "array_equal_to_submitted_expert": bool(np.array_equal(fresh_time, old_time)),
                      "mean_abs_time_difference": float(np.abs(delta).mean()),
                      "max_abs_time_difference": float(np.abs(delta).max())}
        return record, delta
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(one, seeds))
    deployment_delta = .5 * np.mean([d for _, d in results], axis=0)
    save(out / "comparison.json", {"expert_comparisons": [r for r, _ in results],
         "assembled_time_change_if_frozen_MDV2_retained": {"mean_absolute": float(np.abs(deployment_delta).mean()),
             "maximum_absolute": float(np.abs(deployment_delta).max())},
         "official_score_inferred": False, "no_test_labels_used": True,
         "inputs_unchanged": all(sha(p) == h for p, h in json.loads((out / "inputs.json").read_text(encoding="utf-8")).items())})
    print("T2_EXPERT_REPLAY_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("setup", "parent", "attention", "deep", "target", "t2_experts"))
    args = parser.parse_args()
    os.environ["PYTHONHASHSEED"] = "0"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    globals()[args.phase]()
