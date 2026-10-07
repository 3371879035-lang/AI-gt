"""Describe submitted prediction dispersion without accessing hidden targets."""
from pathlib import Path
import csv
import hashlib
import io
import json
import zipfile
import numpy as np

ROOT = Path(r"D:\AI+钢铁")
HERE = Path(__file__).resolve().parent
RECEIPTS = ROOT / "research/submission_feedback_20261001/MATCHED_OFFICIAL_RECEIPTS.json"
PATHS = {
    "01_T2W07b_TrainCal_Rebuilt": ROOT / "research/five_candidates_20260930/packages/01_T2W07b_TrainCal_Rebuilt/求放过_bf_tap_predict_round2.zip",
    "05_IronK3p5_x_W07bTrainCal_Rebuilt": ROOT / "releases/five_candidates_20260930_late/05_IronK3p5_x_W07bTrainCal_Rebuilt/求放过_bf_tap_predict_round2.zip",
    "04_IronK3p5_Parameter_Rebuilt": ROOT / "releases/five_candidates_20260930_late/04_IronK3p5_Parameter_Rebuilt/求放过_bf_tap_predict_round2.zip",
    "03_narrow_c41_Rebuilt": ROOT / "research/five_candidates_20260930/packages/03_narrow_c41_Rebuilt/求放过_bf_tap_predict_round2.zip",
    "02_deep_c238_Rebuilt": ROOT / "research/five_candidates_20260930/packages/02_deep_c238_Rebuilt/求放过_bf_tap_predict_round2.zip",
}

def sha(value):
    return hashlib.sha256(value).hexdigest()

def describe(values):
    values = np.asarray(values, dtype=np.float64)
    return {"min": float(values.min()), "median": float(np.median(values)),
            "mean": float(values.mean()), "p90": float(np.quantile(values, .9)),
            "p95": float(np.quantile(values, .95)), "max": float(values.max())}

def main():
    source = json.loads(RECEIPTS.read_text(encoding="utf-8-sig"))
    receipts = {item["candidate"]: item for item in source["ranked_five_candidate_receipts"]}
    items, predictions, common_ids = [], [], None
    for name, path in PATHS.items():
        blob = path.read_bytes()
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            assert z.namelist() == ["result.csv"]
            assert z.testzip() is None
            raw = z.read("result.csv")
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        assert len(rows) == 322
        ids = [r["sample_id"] for r in rows]
        assert len(set(ids)) == 322
        if common_ids is None:
            common_ids = ids
        assert ids == common_ids
        pred = np.array([[float(r["pred_tap_iron"]), float(r["pred_tap_time_len"])] for r in rows])
        assert np.isfinite(pred).all() and (pred > 0).all()
        receipt = receipts[name]
        assert sha(blob) == receipt["uploaded_zip_sha256"]
        assert sha(raw) == receipt["csv_sha256"]
        items.append({"candidate": name, "path": str(path), "zip_sha256": sha(blob),
                      "csv_sha256": sha(raw), "official_score_user_transcribed": receipt["reported_receipt"]["score"]})
        predictions.append(pred)
    bank = np.stack(predictions, axis=0)
    summaries, details = {}, [{"sample_id": v} for v in common_ids]
    for col, target in enumerate(("pred_tap_iron", "pred_tap_time_len")):
        unique = []
        groups = []
        for i, p in enumerate(bank[:, :, col]):
            match = next((k for k, old in enumerate(unique) if np.array_equal(old, p)), None)
            if match is None:
                unique.append(p)
                groups.append([items[i]["candidate"]])
            else:
                groups[match].append(items[i]["candidate"])
        mat = np.stack(unique)
        lower, upper = mat.min(axis=0), mat.max(axis=0)
        center = np.median(mat, axis=0)
        width = upper - lower
        summaries[target] = {
            "distinct_complete_prediction_columns": len(unique),
            "exact_duplicate_groups": groups,
            "range_width_in_original_csv_units": describe(width),
            "relative_width_percent_of_median_prediction": describe(width / center * 100),
            "rows_with_nonzero_range": int((width > 0).sum()),
            "mean_absolute_prediction_difference_from_best_of_these_five": [
                {"candidate": items[i]["candidate"], "value": float(np.mean(np.abs(p - bank[0, :, col])))}
                for i, p in enumerate(bank[:, :, col])],
            "truth_coverage": None,
            "coverage_unavailable_reason": "No hidden test labels were read, reconstructed, or estimated from scores.",
        }
        for i, row in enumerate(details):
            row[target] = {"min": float(lower[i]), "median": float(center[i]),
                           "max": float(upper[i]), "width": float(width[i]),
                           "distinct_values_at_this_row": int(len(np.unique(mat[:, i])))}
    detail_path = HERE / "PRIVATE_SUBMISSION_PREDICTION_RANGES.json"
    detail_path.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = {
        "status": "historical_submitted_prediction_ranges_measured",
        "scope": "Five hash-bound, user-reported actual submissions located within this task workspace; not all historical submissions",
        "samples": 322, "artifacts": items, "receipt_source": str(RECEIPTS),
        "receipt_source_sha256": sha(RECEIPTS.read_bytes()),
        "official_scores_used_only_as_candidate_metadata": True,
        "official_hidden_labels_accessed": False,
        "official_score_equations_used_for_label_reconstruction": False,
        "new_competition_predictions_created": False,
        "source_artifacts_modified": False,
        "summary": summaries,
        "private_per_sample_range_path": str(detail_path),
        "private_per_sample_range_sha256": sha(detail_path.read_bytes()),
        "interpretation": [
            "Prediction dispersion is a valid descriptive analysis and is distinct from recovering hidden labels.",
            "An interval bounded by historical model predictions is not a verified truth-containing interval.",
            "Duplicate target columns are counted once even when different submitted ZIPs used them.",
            "No midpoint, median, clipping, or score-fitted adjustment was exported as a candidate.",
            "E235/E217 files lie in another task directory and are not included in this workspace-only measurement.",
            "The previous best 96.5134 artifact remains unbound; no model name was inferred from that score."
        ],
    }
    (HERE / "SUBMISSION_PREDICTION_RANGE_AUDIT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"samples": 322, "submitted_artifacts": len(items), "summary": summaries}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
