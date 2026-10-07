"""Read completed research summaries; never load models or run old experiments."""
from pathlib import Path
import hashlib
import json
import re
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

def ref(p):
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}

def selected_facts(value, prefix="", depth=0):
    rows = []
    if depth > 6:
        return rows
    if isinstance(value, dict):
        for k, v in value.items():
            name = prefix + "/" + k
            if re.search(r"interpret|conclusion|limitation|decision|mean_delta|winner.*strong|strong.*mean|negative_result|promotion|undertrain|not_proof|actual.*updates", k, re.I):
                if len(json.dumps(v, ensure_ascii=False)) < 4500:
                    rows.append({"field": name, "value": v})
            elif isinstance(v, dict):
                rows.extend(selected_facts(v, name, depth + 1))
    return rows

def main():
    registry_path = ROOT / "research/bold_search_20261002/PHASES_REVIEWED.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8-sig"))
    reports = []
    for phase in registry["phases"]:
        directory = Path(phase["phase"])
        for name in ["ROOT_CURVE_INTERPRETATION.json", "FEEDBACK_REVIEW.json", "REPORT.json"]:
            p = directory / name
            if p.is_file():
                d = json.loads(p.read_text(encoding="utf-8-sig"))
                reports.append({"phase": directory.name, "prior_registry_jobs_including_controls_refits": phase["unique_RESULT_count"], "ref": ref(p), "summary_keys": list(d), "facts": selected_facts(d)})
                break
    night = ROOT / "research/overnight_breakthrough_20261003"
    for p in sorted(night.glob("*/ROOT_CURVE_INTERPRETATION.json")):
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        reports.append({"phase": "overnight/" + p.parent.name, "ref": ref(p), "summary_keys": list(d), "facts": selected_facts(d)})
    extra = [
        ROOT / "research/bold_search_20261002/TRAINING_BUDGET_DIAGNOSTIC_2100.json",
        night / "ROOT_MECHANISM_DIAGNOSTIC_REVIEW.json",
        night / "baseline_recovery/matched_control/REPORT.json",
        ROOT / "research/gpu_next_structure_scout_20261003/feature_contrastive_v1/ROOT_FULL_SAVED_CURVE_SCIENTIFIC_CLOSURE.json",
        ROOT / "research/gpu_next_structure_scout_20261003/followup_model_proposal_v1/root_curve_closure_v1/saved_review_a5c8a3aae89346fbb936dbbd371bc79b/ROOT_SCIENTIFIC_CLOSURE.json",
    ]
    for p in extra:
        d = json.loads(p.read_text(encoding="utf-8-sig"))
        reports.append({"phase": p.parent.name, "ref": ref(p), "summary_keys": list(d), "facts": selected_facts(d)})
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "scope": "Own existing aggregate summaries, not a new review of every training trajectory", "registry": ref(registry_path), "registered_phases": len(registry["phases"]), "historically_reviewed_jobs": registry["total_actual_unique_jobs_reviewed"], "not_distinct_algorithms": True, "summary_documents_read": len(reports), "reports": reports, "model_loads": 0, "new_training": 0, "query_truth_reads": 0, "test_prediction_supervision": False}
    p = OUT / "OWN_HISTORY_INDEX.json"
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ref": ref(p), "registered_phases": len(registry["phases"]), "summary_documents_read": len(reports)}, ensure_ascii=False))

if __name__ == "__main__":
    main()
