r"""Recompute four preselected historical comparisons; never train or rank candidates.

Run from the repository root with D:\python\python.exe -B <this file>.
The only output is PAIRED_AUDIT.json beside this script. All labels are public
training labels. Official receipts are read only after local analysis and used
solely for separate descriptive score differences.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPECTED_ROOT = Path(r"C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁")
OUTPUT = HERE / "PAIRED_AUDIT.json"
SEEDS = (260927, 260928)
NIGHT_SEEDS = (260929, 260930)
DRAWS = 20_000
BATCH_SIZE = 500
INPUTS: dict[str, dict] = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path_in_root(path):
    path = Path(path)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    require(path.is_relative_to(ROOT), f"Input outside audited root: {path}")
    return path


def read_bytes(path):
    path = path_in_root(path)
    data = path.read_bytes()
    key = path.relative_to(ROOT).as_posix()
    record = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    require(key not in INPUTS or INPUTS[key] == record, f"Input changed: {key}")
    INPUTS[key] = record
    return data


def read_json(path):
    return json.loads(read_bytes(path).decode("utf-8-sig"))


def read_npz(path):
    with np.load(io.BytesIO(read_bytes(path)), allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def indices_hash(values):
    # Same explicit representation is used for every protocol and NPZ list.
    return hashlib.sha256(json.dumps(np.asarray(values).tolist()).encode("ascii")).hexdigest()


def array_hash(array):
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes(order="C")).hexdigest()


def same(a, b, message):
    require(np.array_equal(a, b), message)


def metrics(y, pred):
    require(y.shape == pred.shape and y.ndim == 2 and y.shape[1] == 2, "Metric shape mismatch")
    require(np.isfinite(pred).all() and (pred > 0).all(), "Invalid deployed predictions")
    wmape = np.abs(y - pred).sum(axis=0) / np.abs(y).sum(axis=0)
    return {"score": float(100 - 50 * wmape.sum()), "wmape_iron": float(wmape[0]),
            "wmape_time": float(wmape[1]), "n": len(y)}


def difference(y, reference, candidate):
    rm, cm = metrics(y, reference), metrics(y, candidate)
    return {"reference": rm, "candidate": cm, "delta_score": cm["score"] - rm["score"]}


def deployed(mdv2, raw):
    result = mdv2.copy()
    result[:, 1] = 0.5 * mdv2[:, 1] + 0.5 * raw[:, 1]
    return result


def read_stage(stage, fold, all_y, sample_ids):
    run = ROOT / "work" / stage / "runs" / fold
    protocol = read_json(run / "PROTOCOL.json")
    valid = np.asarray(protocol["fold"]["valid"], dtype=np.int64)
    train = np.asarray(protocol["fold"]["train"], dtype=np.int64)
    require(len(np.unique(valid)) == len(valid), "Duplicate validation indices")
    require(len(np.unique(train)) == len(train), "Duplicate training indices")
    require(not np.intersect1d(train, valid).size, "Training/validation overlap")
    require(valid.min() >= 0 and valid.max() < len(all_y), "Validation index out of range")
    require(train.min() >= 0 and train.max() < len(all_y), "Training index out of range")
    cached = read_npz(run / "champion_development_reference.npz")
    same(cached["valid"], valid, "Cached reference validation indices differ")
    mdv2 = read_npz(protocol["fold"]["path"])
    same(mdv2["valid"], valid, "MDV2 validation indices differ")
    same(mdv2["train"], train, "MDV2 training indices differ")
    y = all_y[valid].copy()
    if "y" in mdv2:
        same(mdv2["y"], y, "MDV2 saved labels differ")
    return {"run": run, "valid": valid, "train": train, "y": y,
            "sample_ids": sample_ids[valid], "cached": cached["pred"], "mdv2": mdv2["pred"],
            "identity": {"fold": fold, "stage": stage, "train_n": len(train), "valid_n": len(valid),
                         "valid_indices_sha256": indices_hash(valid), "y_float64_sha256": array_hash(y),
                         "sample_ids_sha256": indices_hash(sample_ids[valid])}}


def expert(stage, job_id):
    path = stage["run"] / "jobs" / job_id / "prediction.npz"
    result = read_json(path.parent / "result.json")
    require(result["id"] == job_id and result["status"] == "completed", "Wrong/incomplete job")
    arrays = read_npz(path)
    require(INPUTS[path.relative_to(ROOT).as_posix()]["sha256"] == result["prediction_sha256"],
            "Prediction file differs from recorded result SHA256")
    same(arrays["valid"], stage["valid"], "Expert validation indices differ")
    same(arrays["train"], stage["train"], "Expert training indices differ")
    if "y" in arrays:
        same(arrays["y"], stage["y"], "Expert saved labels differ")
    return deployed(stage["mdv2"], arrays["raw"])


def assemble(r03_name, r04_name, fold, all_y, sample_ids):
    r03 = read_stage(r03_name, fold, all_y, sample_ids)
    r04 = read_stage(r04_name, fold, all_y, sample_ids)
    for field in ("valid", "train", "y", "sample_ids", "mdv2"):
        same(r03[field], r04[field], f"R03/R04 {field} identity differs")
    products = {s: expert(r03, f"E_product_augmented_s{s}") for s in SEEDS}
    product_refs = {s: expert(r04, f"champion_expert_{s}") for s in SEEDS}
    for seed in SEEDS:
        same(products[seed], product_refs[seed], "R03 candidate/R04 reference predictions differ")
    nights = {s: expert(r03, f"champion_expert_{s}") for s in NIGHT_SEEDS}
    joints = {s: expert(r04, f"F_product_augmented_joint_s{s}") for s in SEEDS}
    for label, rebuilt, cached in (
        ("NightSparse", np.mean(list(nights.values()), axis=0), r03["cached"]),
        ("ProductAugmented", np.mean(list(products.values()), axis=0), r04["cached"]),
    ):
        require(np.max(np.abs(rebuilt - cached)) <= 2e-12, f"{label} saved reference reconstruction failed")
    return {"fold": fold, "valid": r04["valid"], "y": r04["y"], "night": r03["cached"],
            "product": r04["cached"], "joint": np.mean(list(joints.values()), axis=0),
            "product_seeds": products, "joint_seeds": joints, "identity": [r03["identity"], r04["identity"]]}


def pooled(parts):
    result = {k: np.concatenate([part[k] for part in parts])
              for k in ("valid", "y", "night", "product", "joint")}
    for name in ("product_seeds", "joint_seeds"):
        result[name] = {s: np.concatenate([part[name][s] for part in parts]) for s in SEEDS}
    require(len(np.unique(result["valid"])) == len(result["valid"]), "Repeated pooled validation rows")
    return result


def report_points(bundle):
    y = bundle["y"]
    return {"R04_vs_ProductAugmented_two_seed": difference(y, bundle["product"], bundle["joint"]),
            "ProductAugmented_vs_NightSparse_two_seed": difference(y, bundle["night"], bundle["product"]),
            "R04_vs_ProductAugmented_strict_matched_seed": {
                str(s): difference(y, bundle["product_seeds"][s], bundle["joint_seeds"][s]) for s in SEEDS},
            "R04_single_seed_vs_ProductAugmented_two_seed_not_matched": {
                str(s): difference(y, bundle["product"], bundle["joint_seeds"][s]) for s in SEEDS}}


def bootstrap(label, y, reference, candidate, groups, seed):
    # Positive d and score_delta mean lower candidate absolute error.
    d = np.abs(y - reference) - np.abs(y - candidate)
    rng = np.random.default_rng(seed)
    score_draws, time_draws = [], []
    for _ in range(0, DRAWS, BATCH_SIZE):
        indices = np.concatenate([g[rng.integers(0, len(g), size=(BATCH_SIZE, len(g)))]
                                  for g in groups], axis=1)
        score_draws.extend((50 * (d[indices].sum(1) / np.abs(y[indices]).sum(1)).sum(1)).tolist())
        time_draws.extend(d[indices, 1].mean(1).tolist())
    return {"pair": label, **difference(y, reference, candidate), "bootstrap_seed": seed,
            "draws": DRAWS, "batch_size": BATCH_SIZE, "resample_group_sizes": [len(g) for g in groups],
            "score_delta_percentile95": np.percentile(score_draws, [2.5, 97.5]).tolist(),
            "time_abs_error_reduction_mean_minutes": float(d[:, 1].mean()),
            "time_abs_error_reduction_percentile95_minutes": np.percentile(time_draws, [2.5, 97.5]).tolist(),
            "rows_time_error_improved": int((d[:, 1] > 0).sum()),
            "rows_time_error_worse": int((d[:, 1] < 0).sum()),
            "prediction_change_mean_minutes": float(np.abs(candidate[:, 1] - reference[:, 1]).mean()),
            "prediction_change_max_minutes": float(np.abs(candidate[:, 1] - reference[:, 1]).max())}


def official_receipts():
    paths = {"NightSparse": "work/overnight_dream_20260927/official_feedback/sparse_half_OFFICIAL_SCORE.json",
             "ProductAugmented": "work/structural_dream_20260927_r03_submission/official_feedback/OFFICIAL_SCORE.json",
             "R04": "work/structural_dream_20260927_r04_submission/official_feedback/OFFICIAL_SCORE.json"}
    receipts = {name: read_json(path) for name, path in paths.items()}
    for field in ("split", "samples", "answer_sha256"):
        require(len({receipt[field] for receipt in receipts.values()}) == 1, "Official receipt contexts differ")
    fields = ("version", "split", "samples", "score", "wmape_iron", "wmape_time", "answer_sha256", "score_source")
    return {"use": "Descriptive receipt deltas only; never fitted, bootstrapped, or used as training labels",
            "provenance": "User-reported official evaluator feedback; account not independently queried",
            "receipts": {name: {"path": paths[name], **{k: receipt[k] for k in fields}}
                         for name, receipt in receipts.items()},
            "ProductAugmented_minus_NightSparse_score": round(receipts["ProductAugmented"]["score"] - receipts["NightSparse"]["score"], 10),
            "R04_minus_ProductAugmented_score": round(receipts["R04"]["score"] - receipts["ProductAugmented"]["score"], 10),
            "R04_minus_ProductAugmented_time_wmape": round(receipts["R04"]["wmape_time"] - receipts["ProductAugmented"]["wmape_time"], 10),
            "rounding_note": "Reported totals preserved; displayed WMAPE components are rounded"}


def main():
    require(ROOT == EXPECTED_ROOT.resolve() and Path.cwd().resolve() == ROOT, "Run from the specified audited repository root")
    require(HERE == ROOT / "work" / "submission_review_20260927", "Unexpected output directory")
    samples = pd.read_csv(io.BytesIO(read_bytes("work/v20y_final_20260926/data/train_samples.csv")))
    features = pd.read_csv(io.BytesIO(read_bytes("work/v20y_final_20260926/data/train_features.csv")))
    require(samples.sample_id.is_unique and features.sample_id.is_unique, "Duplicate official training IDs")
    require(set(samples.sample_id) == set(features.sample_id), "Training sample/feature ID sets differ")
    merged = samples.merge(features, on="sample_id", how="left", sort=False, validate="one_to_one")
    same(merged.sample_id.to_numpy(), samples.sample_id.to_numpy(), "Training merge changed row order")
    all_y = merged[["tap_iron", "tap_time_len"]].to_numpy(float)
    require(np.isfinite(all_y).all() and (all_y > 0).all(), "Invalid official training labels")
    sample_ids = merged.sample_id.to_numpy()
    dev = [assemble("structural_dream_20260927_r03_hybrid", "structural_dream_20260927_r04", fold, all_y, sample_ids)
           for fold in ("dev0", "dev1", "dev2")]
    confirmation = assemble("structural_dream_20260927_r03_confirm", "structural_dream_20260927_r04_confirm", "confirmation", all_y, sample_ids)
    development = pooled(dev)
    require(len(development["valid"]) == 2065 and len(confirmation["valid"]) == 689, "Unexpected audit sample counts")
    require(not np.intersect1d(development["valid"], confirmation["valid"]).size, "Development/confirmation evaluation overlap")
    same(np.sort(np.concatenate([development["valid"], confirmation["valid"]])), np.arange(len(all_y)), "Evaluation partitions do not cover official training rows exactly")
    offset = 0
    groups = []
    for part in dev:
        groups.append(np.arange(offset, offset + len(part["y"])))
        offset += len(part["y"])
    cy, cg = confirmation["y"], [np.arange(689)]
    bootstraps = [
        bootstrap("R04_vs_ProductAugmented_development", development["y"], development["product"], development["joint"], groups, 20260927),
        bootstrap("R04_vs_ProductAugmented_historical_confirmation", cy, confirmation["product"], confirmation["joint"], cg, 20260928),
        bootstrap("ProductAugmented_vs_NightSparse_development", development["y"], development["night"], development["product"], groups, 20260929),
        bootstrap("ProductAugmented_vs_NightSparse_historical_confirmation", cy, confirmation["night"], confirmation["product"], cg, 20260930),
    ]
    reused = []
    for round_name in ("r03", "r04", "r06", "r09"):
        path = f"work/structural_dream_20260927_{round_name}_confirm/runs/confirmation/PROTOCOL.json"
        protocol = read_json(path)
        va = np.asarray(protocol["fold"]["valid"], dtype=np.int64)
        same(va, confirmation["valid"], f"{round_name} confirmation indices differ")
        same(all_y[va], cy, f"{round_name} confirmation labels differ")
        reused.append({"round": round_name, "protocol": path, "valid_n": len(va),
                       "valid_indices_sha256": indices_hash(va), "y_float64_sha256": array_hash(all_y[va])})
    # Official receipts are deliberately read after all local calculations.
    receipts = official_receipts()
    report = {"schema_version": 1, "status": "completed_verified", "root": str(ROOT),
              "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "runtime": {"numpy": np.__version__, "pandas": pd.__version__},
              "scope": "Read existing predictions and public training labels; four preselected retrospective comparisons; no training, new candidate, proxy, or hidden labels",
              "metric": "100 - 50 * (sum absolute iron error / sum absolute iron truth + sum absolute time error / sum absolute time truth)",
              "sign": "Positive delta_score and absolute-error reduction favor the candidate",
              "bootstrap_method": "Paired row bootstrap; development stratified by the three fixed folds; confirmation one row stratum; same row draws for both predictions and targets; denominators recomputed in each draw; NumPy default_rng; percentile 2.5/97.5; fixed seeds and 20000 draws",
              "limitations": [
                  "Intervals describe only conditional row resampling for the saved predictions; they are not official win probabilities or calibrated guarantees.",
                  "Historically reused development/confirmation labels and adaptive candidate choice are not corrected; freezing one round does not restore fresh holdout independence.",
                  "Rows are treated as exchangeable within each stratum; temporal or operational dependence is not modeled, so interval coverage is not established.",
                  "Bootstrap does not retrain models or capture training-set variation, new training randomness, different training sizes, or hidden-set distribution shift.",
                  "Two model seeds evaluated on the same rows are not two independent data replications.",
                  "R03 ProductAugmented uses seeds 260927/260928 and NightSparse uses 260929/260930; that main comparison is not a strictly matched-seed mechanism effect.",
                  "R04 strict same-seed contrasts and candidate-single-vs-reference-ensemble contrasts are stored separately.",
                  "The R04 official decline cannot establish that submitting unscored R09 would improve the official score.",
              ],
              "checks": {"all_npz_job_hashes_match_saved_results": True, "all_candidate_reference_valid_indices_and_y_match": True,
                         "all_consumed_job_train_indices_match_protocol": True, "train_valid_disjoint_for_consumed_jobs": True,
                         "R03_Product_predictions_exactly_equal_R04_Product_references_per_seed": True,
                         "cached_reference_reconstruction_atol": 2e-12, "evaluation_partitions_cover_2754_training_rows_once": True},
              "fold_identity": [identity for part in dev + [confirmation] for identity in part["identity"]],
              "point_comparisons": {"development": report_points(development), "historical_confirmation": report_points(confirmation),
                                    "development_folds": {part["fold"]: report_points(part) for part in dev}},
              "bootstrap": bootstraps, "confirmation_reuse": {"all_four_ordered_index_arrays_and_y_equal": True,
                                                               "indices_hash_encoding": "sha256(json.dumps(indices.tolist()).encode('ascii'))",
                                                               "records": reused},
              "official_receipts_separate": receipts,
              "input_manifest": dict(sorted(INPUTS.items()))}
    # Fail before writing if an input changed during this audit.
    for name, record in INPUTS.items():
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == record["sha256"], f"Input changed before audit finished: {name}")
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(OUTPUT), "input_files": len(INPUTS),
                      "output_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
                      "bootstrap": [{k: row[k] for k in ("pair", "delta_score", "score_delta_percentile95")} for row in bootstraps]}, indent=2))


if __name__ == "__main__":
    main()
