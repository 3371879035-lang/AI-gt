"""Pool only archived submitted predictions; no target or score inversion."""
from pathlib import Path
import csv
import hashlib
import io
import json
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
FIELDS = ("pred_tap_iron", "pred_tap_time_len")
MODEL_ALIASES = {
    "01_T2W07b_TrainCal_Rebuilt": "W07b/W07b_TrainCal_Rebuilt",
    "C063_Bilinear_user_specified_desktop_zip": "Codex1/C063_Bilinear",
    "V19A_new_direction_combo_probe": "V19A",
    "V18E_direction_1p5x": "V18E",
    "V18D_cat_bag_combo": "V18D",
    "V17_bagged_joint_latent": "V17",
    "V16_pressure_cross_target": "V16",
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(min=float(x.min()), median=float(np.median(x)), mean=float(x.mean()),
                p90=float(np.quantile(x, .9)), p95=float(np.quantile(x, .95)), max=float(x.max()))

def load(item):
    path = Path(item["artifact_path"])
    raw = path.read_bytes()
    if path.suffix.lower() == ".zip":
        if item.get("zip_sha256"):
            assert sha(raw) == item["zip_sha256"], (path, "ZIP hash mismatch")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            assert len(names) == 1 and Path(names[0]).name == "result.csv", (path, names)
            assert z.testzip() is None
            raw = z.read(names[0])
    assert sha(raw) == item["csv_sha256"], (path, "CSV hash mismatch")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    assert len(rows) == 322, (path, len(rows))
    ids = [r["sample_id"] for r in rows]
    assert len(set(ids)) == 322, path
    arr = np.array([[float(r[f]) for f in FIELDS] for r in rows])
    assert np.isfinite(arr).all() and (arr > 0).all(), path
    return ids, arr

def ranges(bank):
    result, per_target = {}, {}
    for j, field in enumerate(FIELDS):
        columns = np.unique(bank[:, :, j], axis=0)
        lo, hi = columns.min(axis=0), columns.max(axis=0)
        med = np.median(columns, axis=0)
        width = hi - lo
        result[field] = {
            "distinct_complete_prediction_columns": len(columns),
            "width_original_csv_units": stats(width),
            "relative_width_percent_of_row_median": stats(width / med * 100),
            "hidden_truth_coverage": None,
        }
        per_target[field] = dict(lower=lo, upper=hi, median=med, width=width)
    return result, per_target

def main():
    inputs = [HERE / "EXPANDED_LOCAL_SUBMISSION_MANIFEST.json", HERE / "GITHUB_HISTORY_AUDIT.json"]
    assert all(p.exists() for p in inputs), "Both local and exact remote manifests must finish first"
    manifests = [json.loads(p.read_text(encoding="utf-8-sig")) for p in inputs]
    historical_records = {}
    for manifest in manifests:
        originals = manifest.get("records", []) if "records" in manifest else (
            manifest.get("verified_predictions", []) + manifest.get("records_without_predictions", []))
        for original in originals:
            name = original.get("model_id", original.get("candidate"))
            name = MODEL_ALIASES.get(name, name)
            assert name is not None
            score = float(original["score"])
            if name in historical_records:
                assert historical_records[name]["score"] == score, (name, "Conflicting recorded scores")
                historical_records[name]["source_records"].append(original)
            else:
                historical_records[name] = dict(model_id=name, score=score, source_records=[original])
    pool, failures, ids = {}, [], None
    for manifest in manifests:
        for original in manifest.get("verified_predictions", []):
            item = dict(original)
            item["candidate"] = item.get("candidate", item.get("model_id"))
            if item.get("local_csv_path"):
                item["repository_prediction_path"] = item["artifact_path"]
                item["artifact_path"] = item["local_csv_path"]
            new_ids, pred = load(item)
            if ids is None:
                ids = new_ids
            if set(new_ids) != set(ids):
                failures.append({"candidate": item["candidate"], "reason": "Different 322-row ID set"})
                continue
            if new_ids != ids:
                positions = {v: i for i, v in enumerate(new_ids)}
                pred = pred[[positions[v] for v in ids]]
            key = item["csv_sha256"]
            if key in pool:
                assert np.array_equal(pool[key]["prediction"], pred)
                existing = pool[key]
                existing["aliases"].append(item)
                if float(item["score"]) != float(existing["item"]["score"]):
                    existing["score_discrepancy"] = True
                continue
            pool[key] = {"item": item, "prediction": pred, "aliases": []}
    entries = sorted(pool.values(), key=lambda e: (-float(e["item"]["score"]), e["item"]["candidate"]))
    assert len(entries) >= 20
    bank = np.stack([e["prediction"] for e in entries])
    all_summary, details = ranges(bank)
    top8_summary, _ = ranges(bank[:8])
    private = []
    for i, value in enumerate(ids):
        row = {"sample_id": value}
        for field in FIELDS:
            row[field] = {k: float(v[i]) for k, v in details[field].items()}
        private.append(row)
    detail_path = HERE / "PRIVATE_EXPANDED_PREDICTION_RANGES.json"
    detail_path.write_text(json.dumps(private, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    public_entries = [{**e["item"], "duplicate_archive_aliases": e["aliases"],
                       "same_csv_has_conflicting_score_records": e.get("score_discrepancy", False)} for e in entries]
    prediction_models = {MODEL_ALIASES.get(i["candidate"], i["candidate"]) for i in public_entries}
    for i in public_entries:
        for alias in i["duplicate_archive_aliases"]:
            name = alias["candidate"]
            prediction_models.add(MODEL_ALIASES.get(name, name))
    missing = [r for name, r in historical_records.items() if name not in prediction_models]
    report = {
        "status": "expanded_local_remote_and_context_submitted_prediction_dispersion_audited",
        "samples": len(ids), "distinct_csv_artifacts_in_range_analysis": len(entries),
        "distinct_scored_model_records": len(historical_records),
        "historical_model_alias_deduplication": MODEL_ALIASES,
        "scored_models_without_usable_predictions": missing,
        "historical_scored_model_records": sorted(historical_records.values(), key=lambda r: (-r["score"], r["model_id"])),
        "archive_records_are_user_reported_official_receipts_not_new_platform_queries": True,
        "source_manifests": [{"path": str(p), "sha256": sha(p.read_bytes())} for p in inputs],
        "ranked_submitted_artifacts": public_entries,
        "all_historical_predictions_summary": all_summary,
        "top_eight_by_recorded_official_score_descriptive_summary": top8_summary,
        "top_eight_candidates": [e["item"]["candidate"] for e in entries[:8]],
        "top_eight_purpose": "Descriptive quality stratification only, no fitted threshold, candidate correction, or export",
        "excluded_different_id_sets": failures,
        "private_per_sample_range_path": str(detail_path),
        "private_per_sample_range_sha256": sha(detail_path.read_bytes()),
        "hidden_truth_access_or_reconstruction": False,
        "official_scores_used_for_per_row_targets_or_inverse_equations": False,
        "new_submission_file_or_model_training": False,
        "limitations": [
            "The full archive pool includes weak models: a wider historical range is not proof of accurate bounds.",
            "Neither all-history nor top-eight intervals have demonstrated hidden-label coverage.",
            "Missing prediction artifacts remain documented in the source manifests and cannot contribute bounds.",
            "Same CSV bytes are counted once; distinct numeric target columns are separately deduplicated.",
            "A filename-associated receipt is distinguished from a contemporaneously hash-bound receipt in the source metadata."
        ],
    }
    (HERE / "EXPANDED_SUBMISSION_RANGE_AUDIT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"distinct_csv_artifacts": len(entries), "samples": len(ids),
                      "distinct_scored_models": len(historical_records),
                      "models_without_predictions": [r["model_id"] for r in missing],
                      "all_history": all_summary, "top_eight": top8_summary,
                      "top_eight_candidates": report["top_eight_candidates"],
                      "excluded": failures}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
