"""Join pre-submission local evidence to separate official receipt deltas.

This is a retrospective audit, not a leaderboard predictor or a model selector.
No training, test input, hidden label, or hyperparameter optimization is used.
"""
from pathlib import Path
import csv
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sources = {}


def read(relative):
    path = ROOT / relative
    sources[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding="utf8"))


def row(review, identity):
    return next(item for item in review["rows"] if item["id"] == identity)


def main():
    ledger_path = ROOT / "SUBMISSION_LEDGER.csv"
    sources["SUBMISSION_LEDGER.csv"] = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
    with ledger_path.open(encoding="utf8", newline="") as stream:
        ledger = {item["version"]: item for item in csv.DictReader(stream)}
    cases = []

    def add(candidate, reference, local, note):
        candidate_score = float(ledger[candidate]["score"])
        reference_score = float(ledger[reference]["score"])
        cases.append(dict(candidate=candidate, reference=reference,
                          local_deltas=local, official=dict(candidate=candidate_score,
                          reference=reference_score, delta=round(candidate_score-reference_score, 4)),
                          identity_note=note))

    v20 = "V20Y_Iron2p5_V18E_Time"
    mdv = "MDV2_TimeResidual_322"
    half = "Night_SparseAttention_Half_322"
    product = "ProductAugmented_322"
    base = "work/massdream_rrsi_v2_20260926/submissions/"
    time = read(base + "MDV2_TimeResidual_20260926/VERIFIED.json")
    attention = read(base + "MDV2_Attention_Dual_1p5_20260926/VERIFIED.json")
    add(mdv, v20, dict(development=time["development_delta_score"],
                      historical_confirmation=time["confirmation_delta_score"]),
        "Exact delivered seed260926 recipe; 25 percent residual Time expert.")
    add("MDV2_Attention_Dual_1p5_322", v20,
        dict(development=attention["development_delta_score"], historical_confirmation=None),
        "Exact delivered seed260926 recipe including 1.5x extrapolation, not raw Attention.")
    night = read("work/overnight_dream_20260927/runs/night_01/reviews/confirmation_aggregate.json")
    half_local = next(item for item in night["results"] if item["finalist"] == "sparse_half")
    calibration = next(item for item in night["results"] if item["finalist"] == "sparse_calibrated_5fold")
    add(half, mdv, dict(development=None, historical_confirmation=half_local["mean_delta"]),
        "Actual deployed seed260929/260930 arithmetic mean; fixed half blend.")
    add("Night_SparseAttention_Calibrated5_322", half,
        dict(development=None, historical_confirmation=calibration["mean_prediction_metrics"]["score"]-
             half_local["mean_prediction_metrics"]["score"]),
        "Same expert seeds, different predeclared training-only calibration.")
    for name, candidate, reference, identity, baseline_key in [
        ("r03", product, half, "E_product_augmented_two_seed", "baseline"),
        ("r04", "AugmentedSparseJoint_322", product, "F_product_augmented_joint_two_seed", "reference"),
    ]:
        dev_dir = "r03_hybrid" if name == "r03" else "r04"
        dev = read(f"work/structural_dream_20260927_{dev_dir}/POOLED_REVIEW.json")
        confirm = read(f"work/structural_dream_20260927_{name}_confirm/POOLED_REVIEW.json")
        local = {}
        for label, review in [("development", dev), ("historical_confirmation", confirm)]:
            current = row(review, identity)
            delta = current["metrics"]["score"] - review[baseline_key]["score"]
            assert abs(delta-current["delta"]) < 1e-10
            local[label] = delta
        note = ("Candidate27/28 versus deployed Night29/30; complete-pipeline comparison, not same-seed causal ablation."
                if name == "r03" else "Both candidate and reference use seed260927/260928.")
        add(candidate, reference, local, note)

    output = dict(purpose="Retrospective ranking/selection audit only", cases=cases,
                  missing_values="Not established for this exact deployment comparison, not zero.",
                  separation="Local deltas compare local with local; official deltas compare receipts with receipts.",
                  limitations=["Small adaptively selected history; no calibrated probability or universal ranking rule.",
                               "Official receipts were supplied by the user, not independently queried.",
                               "Repeated confirmation is not a fresh holdout; no hidden labels inferred."],
                  input_sha256=sources)
    (HERE / "COMPARISONS.json").write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n", encoding="utf8", newline="\n")
    print(json.dumps({"comparisons": len(cases), "no_training": True, "output": "COMPARISONS.json"}))


if __name__ == "__main__":
    main()
