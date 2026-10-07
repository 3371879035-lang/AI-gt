"""Read-only inference checks for the frozen 96.513 submission. No fitting."""
from pathlib import Path
import os
import sys
import json
import hashlib
import importlib.util

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
import ssl
import socket

ROOT = Path(__file__).resolve().parent
KIT = Path(r"D:\AI+钢铁\releases\five_candidates_20260930_late\MODEL_REPRODUCTION")
DATA = Path(r"D:\AI+钢铁\research\t2_full_reproduction_20260930\clean_room_final\T2_model_reproduction\data")
FIT = Path(r"D:\AI+钢铁\research\five_candidates_20260930\fit_reports")
torch.set_num_threads(1)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runtime = load("compliance_t2_runtime", KIT / "t2/runtime.py")
helper = load("compliance_best_members", KIT / "base_inference.py")
candidate = json.loads((KIT / "FROZEN_SELECTION.json").read_text("utf-8"))["candidates"][0]
network_attempts = []


def reject_network(*args, **kwargs):
    network_attempts.append("socket_creation")
    raise RuntimeError("Audit inference must remain offline")


socket.socket = reject_network


def predict(frame):
    parent, parts = runtime.predict_frame(frame, models=KIT / "t2/models", return_parts=True)
    members = np.array([
        helper.predict_member(KIT / "models" / (member["rebuilt_job"] + ".pt"), frame)
        if "rebuilt_job" in member
        else parts["expert_times"][runtime.SEEDS.index(member["seed"])]
        for member in candidate["members"]
    ])
    roles = candidate["roles"]
    time = .5 * (.7 * parts["actual_baseline_time"] + .3 * members[roles["base6"]].mean(0))
    time += .5 * members[roles["top16"]].mean(0)
    time -= candidate["training_only_calibration_minutes"]
    return np.c_[parent[:, 0], time]


frame = runtime.read_frame(DATA, "test")
reference = predict(frame)
permutation = np.random.default_rng(1001).permutation(len(frame))
shuffled = predict(frame.iloc[permutation].reset_index(drop=True))
restored = shuffled[np.argsort(permutation)]
renamed = frame.copy()
renamed["sample_id"] = [f"AUDIT_ID_{index}" for index in range(len(frame))]
renamed_predictions = predict(renamed)
subset_indices = np.array([0, 1, 16, 37, 99, 160, 221, 300, 321])
subset = predict(frame.iloc[subset_indices].reset_index(drop=True))
bad = frame.copy()
bad["tap_iron"] = 0.0  # Schema sentinel, never a test label and never fitted.
try:
    runtime.predict_frame(bad, models=KIT / "t2/models")
except ValueError as error:
    target_rejected = "includes target" in str(error)
else:
    target_rejected = False

model_checks = []
for member in candidate["members"]:
    if "rebuilt_job" not in member:
        continue
    job = member["rebuilt_job"]
    report = json.loads((FIT / (job + ".json")).read_text("utf-8"))
    artifact_hash = hashlib.sha256((KIT / "models" / (job + ".pt")).read_bytes()).hexdigest()
    model_checks.append({
        "job": job,
        "model_matches_training_report": artifact_hash == report["parameters_sha256"],
        "training_rows": report["train_rows"],
        "evaluation_labels_used": report["evaluation_labels_used"],
        "evaluation_features_used_for_fitting": report["evaluation_features_used_for_fitting"],
        "training_data_sha256": report["training_data_sha256"],
    })

result = {
    "candidate": candidate["id"],
    "purpose": "Inference invariance and artifact provenance; no fit and no official evaluation.",
    "network_attempts": len(network_attempts),
    "sample_id_rename_max_absolute_difference": np.max(np.abs(reference - renamed_predictions), axis=0).tolist(),
    "row_permutation_max_absolute_difference": np.max(np.abs(reference - restored), axis=0).tolist(),
    "batch_subset_max_absolute_difference": np.max(np.abs(reference[subset_indices] - subset), axis=0).tolist(),
    "difference_units": ["tons", "minutes"],
    "test_label_column_rejected": target_rejected,
    "rebuilt_models_match_training_reports": model_checks,
    "training_hashes": sorted(set(check["training_data_sha256"] for check in model_checks)),
    "source_origin": "Competition archive origin confirmed by user; not an independently retrieved portal copy.",
}

# Preserve the initial strict check. Tiny batch-dependent float32 rounding is
# investigated independently; it is not silently labelled an organizer limit.
initial_pass = bool(
    target_rejected
    and not network_attempts
    and np.allclose(reference, renamed_predictions, rtol=0, atol=1e-6)
    and np.allclose(reference, restored, rtol=0, atol=1e-6)
    and np.allclose(reference[subset_indices], subset, rtol=0, atol=1e-6)
    and all(check["model_matches_training_report"] and check["training_rows"] == 2754
            and not check["evaluation_labels_used"] and not check["evaluation_features_used_for_fitting"]
            for check in model_checks)
)
result["initial_fixed_1e_6_absolute_check_passed"] = initial_pass
(ROOT / "INITIAL_FLOAT32_CHECKS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

original_tensor = torch.tensor
original_load_state = torch.nn.Module.load_state_dict


def diagnostic_tensor(*args, **kwargs):
    if kwargs.get("dtype") == torch.float32:
        kwargs["dtype"] = torch.float64
    return original_tensor(*args, **kwargs)


def diagnostic_load_state(module, *args, **kwargs):
    status = original_load_state(module, *args, **kwargs)
    module.double()
    return status


# Same saved weights promoted to float64 in this audit process only. The
# deployment artifacts and their original float32 inference remain untouched.
try:
    torch.tensor = diagnostic_tensor
    torch.nn.Module.load_state_dict = diagnostic_load_state
    double_reference = predict(frame)
    double_permuted = predict(frame.iloc[permutation].reset_index(drop=True))[np.argsort(permutation)]
    double_subset = predict(frame.iloc[subset_indices].reset_index(drop=True))
finally:
    torch.tensor = original_tensor
    torch.nn.Module.load_state_dict = original_load_state

result["float64_precision_diagnostic"] = {
    "same_saved_weights_promoted_in_memory_only": True,
    "row_permutation_max_absolute_difference": np.max(np.abs(double_reference - double_permuted), axis=0).tolist(),
    "batch_subset_max_absolute_difference": np.max(np.abs(double_reference[subset_indices] - double_subset), axis=0).tolist(),
    "test_calibration_and_saved_artifacts_changed": False,
}
result["float32_subset_difference_within_one_output_ulp"] = bool(
    np.all(np.abs(reference[subset_indices] - subset) <= np.maximum(np.spacing(reference[subset_indices].astype(np.float32)), 1e-9))
)
result["passed"] = bool(
    target_rejected and not network_attempts
    and np.array_equal(reference, renamed_predictions)
    and np.allclose(double_reference, double_permuted, rtol=0, atol=1e-9)
    and np.allclose(double_reference[subset_indices], double_subset, rtol=0, atol=1e-9)
    and result["float32_subset_difference_within_one_output_ulp"]
    and all(check["model_matches_training_report"] and check["training_rows"] == 2754
            and not check["evaluation_labels_used"] and not check["evaluation_features_used_for_fitting"]
            for check in model_checks)
)
result["interpretation"] = "No detected ID dependence or batch-statistic calibration; float32 batch variation is below one output ULP and falls to rounding noise at float64. Audit thresholds are not organizer tolerances."
(ROOT / "INFERENCE_AND_TRAINING_CHECKS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({key: value for key, value in result.items() if key != "rebuilt_models_match_training_reports"}, ensure_ascii=False))
if not result["passed"]:
    sys.exit(1)
