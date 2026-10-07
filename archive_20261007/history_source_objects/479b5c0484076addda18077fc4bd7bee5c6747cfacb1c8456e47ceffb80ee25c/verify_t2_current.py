"""Independent frozen-model inference audit; reference files are read afterwards."""
from pathlib import Path
import sys, socket, json, hashlib, time, datetime
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PACKAGE = Path(r"D:\AI+钢铁\research\t2_full_reproduction_20260930\clean_room_final\T2_model_reproduction")
REFERENCE = Path(r"D:\AI+钢铁\T2_repro_kit\result.csv")
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
output = HERE / ("T2_fresh_inference_" + stamp + ".csv")
report_path = HERE / ("T2_FRESH_VERIFICATION_" + stamp + ".json")
network_attempts = []
opened = []
phase = "initialization"

def block_network(*args, **kwargs):
    network_attempts.append(str(args[:1]))
    raise RuntimeError("Network forbidden in reproduction audit")

socket.socket.connect = block_network
socket.socket.connect_ex = block_network
socket.create_connection = block_network

def audit(event, args):
    if event.startswith("socket.") and event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname"}:
        block_network(event)
    if event == "open" and phase == "inference" and isinstance(args[0], (str, bytes)):
        p = Path(args[0]).resolve()
        if p.is_relative_to(Path(r"D:\AI+钢铁")):
            if not p.is_relative_to(PACKAGE):
                raise RuntimeError("Inference attempted project file outside frozen package: " + str(p))
            # Only parameters, source, and the two legitimate query tables may be opened.
            rel = p.relative_to(PACKAGE)
            allowed = rel.parts[0] in {"source", "models"} or rel.as_posix() in {
                "data/test_samples.csv", "data/test_features.csv", "runtime.py"
            }
            if not allowed:
                raise RuntimeError("Inference attempted non-model/cache artifact: " + str(p))
            opened.append(rel.as_posix())

sys.addaudithook(audit)
sys.path.insert(0, str(PACKAGE))
import runtime

started = time.perf_counter()
phase = "inference"
frame = runtime.read_frame(PACKAGE / "data", "test")
pred, parts = runtime.predict_frame(frame, return_parts=True)
renamed = frame.copy()
renamed["sample_id"] = ["AUDIT_" + str(i) for i in range(len(frame))]
rename_pred = runtime.predict_frame(renamed)
base_two = runtime.predict_frame(frame.iloc[:2].copy())
changed = frame.iloc[:2].copy()
changed["coal_rate"] += 1
changed_pred = runtime.predict_frame(changed)
rejected_target = False
try:
    forbidden = frame.iloc[:2].copy()
    forbidden["tap_time_len"] = 1.0
    runtime.predict_frame(forbidden)
except ValueError:
    rejected_target = True
elapsed = time.perf_counter() - started
phase = "reference_comparison"
actual_sha = runtime.write_result(output, frame.sample_id, pred)
reference_sha = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
assert reference_sha == "1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a"
reference = pd.read_csv(REFERENCE)
assert reference.sample_id.tolist() == frame.sample_id.tolist()
target_cols = ["pred_tap_iron", "pred_tap_time_len"]
delta = abs(pred - reference[target_cols].to_numpy(float))
expert_checks = {}
for i, seed in enumerate(runtime.SEEDS):
    old = np.load(REFERENCE.parent / "experts" / ("pred_" + str(seed) + ".npz"))["pred"][:, 1]
    current = parts["expert_times"][i]
    expert_checks[str(seed)] = {
        "array_equal": bool(np.array_equal(current, old)),
        "maximum_absolute_difference_minutes": float(abs(current - old).max()),
    }
report = {
    "verified_at": datetime.datetime.now().astimezone().isoformat(),
    "package": str(PACKAGE),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "rows": len(frame), "output": str(output), "result_sha256": actual_sha,
    "reference_sha256": reference_sha,
    "byte_identical": actual_sha == reference_sha,
    "network_attempts": len(network_attempts),
    "model_inference_seconds_including_behavior_checks": elapsed,
    "inference_project_reads": sorted(set(opened)),
    "inference_reads_restricted_to_models_source_and_query_features": True,
    "reference_loaded_only_after_inference": True,
    "target_units": ["tons", "minutes"],
    "target_max_absolute_difference": delta.max(0).tolist(),
    "target_mean_absolute_difference": delta.mean(0).tolist(),
    "six_experts": expert_checks,
    "sample_id_rename_invariant": bool(np.array_equal(pred, rename_pred)),
    "feature_change_changes_predictions": bool(abs(base_two - changed_pred).max() > 1e-8),
    "target_fields_rejected": rejected_target,
    "local_numerical_tolerance": 1e-6,
    "within_local_numerical_tolerance": bool((delta <= 1e-6).all()),
    "local_tolerance_is_not_organizer_approval": True,
    "official_reevaluation": False,
    "data_official_origin_and_snapshot_time_provenance": "pending external source confirmation",
    "full_historical_compliance_certified": False,
    "supersedes": "Old cached-assembly or pre-restoration mismatch reports only for current frozen inference chain",
}
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in report.items() if k != "inference_project_reads"}, ensure_ascii=False, indent=2))
print("REPORT=" + str(report_path))
assert not network_attempts
assert report["within_local_numerical_tolerance"]
assert all(x["array_equal"] for x in expert_checks.values())
assert report["sample_id_rename_invariant"] and report["feature_change_changes_predictions"]
assert rejected_target
