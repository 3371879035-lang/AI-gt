# -*- coding: utf-8 -*-
"""Load 181 exported expert parameter files and infer, without fitting.

Only the member-identity list, checkpoint manifest, parameters and test feature
tables enter prediction. Frozen reference prediction arrays are never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import distribution_x as D
import data_io as core

HERE = Path(__file__).resolve().parent
MAT = HERE.parents[2]
TIME = MAT / "AIC-2026-53177580-模型文件与运行环境" / "time"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    started = time.perf_counter()
    manifest_path = a.model_dir / "MODEL_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "aic_time_expert_manifest_v1" or manifest.get("format_version") != 1:
        raise ValueError("Unsupported expert manifest")
    keys = json.loads((TIME / "expert_keys.json").read_text(encoding="utf-8"))
    members = [(f, v, int(s)) for f, v, s in keys] + [("poolT", None, s) for s in range(500001, 500041)]
    if len(keys) != 141 or len(set(members)) != 181 or len(members) != 181:
        raise ValueError("Expected unique 141+40 expert identities")
    entries = manifest["entries"]
    if not manifest.get("complete_181") or manifest.get("member_count") != 181 or len(entries) != 181:
        raise ValueError("Incomplete expert parameter bundle")
    if [(e["family"], e["variant"], e["seed"]) for e in entries] != members:
        raise ValueError("Manifest members/order differ from the declared 181 experts")
    for name, expected in manifest["source_files_sha256"].items():
        if Path(name).name != name or sha(HERE / name) != expected:
            raise ValueError("Inference/training provenance source hash differs: " + name)
    # read_test merges the two test tables and returns only legal input fields.
    # No read_train/fit function or frozen prediction cache is called below.
    frame = core.read_test(a.data_dir)
    x = frame[core.ALL_FEATURES].to_numpy(float)
    a.work.mkdir(parents=True, exist_ok=True)
    outputs, records = [], []
    for e, (family, variant, seed) in zip(entries, members):
        stem = "%s_%s_%s" % (family, variant or "base", seed)
        name = stem + ".pt"
        if e["checkpoint"] != name:
            raise ValueError("Checkpoint path/member mismatch")
        checkpoint = a.model_dir / name
        if sha(checkpoint) != e["sha256"]:
            raise ValueError("Checkpoint hash mismatch: " + name)
        _, c = D.load_checkpoint(checkpoint)
        if c["recipe"] != e["recipe"] or c["seed"] != seed or c["selected_epochs"] != e["selected_epochs"]:
            raise ValueError("Checkpoint metadata mismatch: " + name)
        if c["source_sha256"] != e["source_sha256"] or c["training_metadata"]["training_data_sha256"] != e["training_data_sha256"]:
            raise ValueError("Checkpoint provenance mismatch: " + name)
        for key in ("active_target_indices", "input_feature_names", "network_feature_names"):
            if c[key] != e[key]:
                raise ValueError("Checkpoint feature/target contract mismatch: " + name)
        if 1 not in c["active_target_indices"]:
            raise ValueError("Expert lacks active Time target")
        pred = D.predict_checkpoint(checkpoint, x, feature_names=core.ALL_FEATURES)
        time_pred = np.asarray(pred[:, c["active_target_indices"].index(1)], float)
        if time_pred.shape != (len(frame),) or not np.isfinite(time_pred).all() or (time_pred <= 0).any():
            raise ValueError("Invalid expert prediction: " + name)
        out = a.work / (stem + ".npy")
        np.save(out, time_pred)
        outputs.append(time_pred)
        records.append({"family": family, "variant": variant, "seed": seed,
                        "checkpoint": name, "checkpoint_sha256": e["sha256"],
                        "prediction_file": out.name, "prediction_sha256": sha(out),
                        "rows": len(time_pred)})
    matrix = np.stack(outputs)
    np.savez(a.work / "experts_time_from_weights.npz", pool=matrix[:141], poolT=matrix[141:], all=matrix)
    report = {"member_count": len(outputs), "rows": len(frame), "matrix_shape": list(matrix.shape),
              "sample_ids": [str(x) for x in frame.sample_id.tolist()],
              "sample_ids_sha256": hashlib.sha256(json.dumps([str(x) for x in frame.sample_id.tolist()],
                   ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest(),
              "manifest_sha256": sha(manifest_path),
              "test_input_csv_sha256": {n: sha(a.data_dir / n) for n in ("test_samples.csv", "test_features.csv")},
              "fit_called": False, "test_labels_used": False, "reference_predictions_read": False,
              "all_models_frozen": True, "seconds": time.perf_counter() - started, "members": records}
    (a.work / "PREDICT_WEIGHTS_REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("member_count", "rows", "matrix_shape", "fit_called", "reference_predictions_read", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
