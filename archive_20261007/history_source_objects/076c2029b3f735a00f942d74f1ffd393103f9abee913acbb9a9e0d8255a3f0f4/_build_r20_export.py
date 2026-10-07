import sys, importlib.util, json, hashlib, time
from pathlib import Path

v20 = Path(r"C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work\v20y_final_20260926")
r20 = Path(r"C:\Users\huani\.codex\worktrees\duration-ordinal\AI+钢铁\work\structural_dream_20260927_r20_mechanisms")
sys.path.insert(0, str(v20))
sys.path.insert(0, str(r20))
from core import read_train, read_test, ALL_FEATURES

TARGETS = ["tap_iron", "tap_time_len"]
spec = importlib.util.spec_from_file_location("r20_oof5", r20 / "oof5.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

print("loading data", flush=True)
train = read_train(v20 / "data")
test = read_test(v20 / "data")
print("rows", len(train), len(test), flush=True)
recipe = {"family": "oof_soft_tree_iron", "mode": "oof_mix", "target_scope": "iron"}
t0 = time.time()
pred, meta = m.fit_predict(
    recipe,
    train[ALL_FEATURES].to_numpy(float),
    train[TARGETS].to_numpy(float),
    test[ALL_FEATURES].to_numpy(float),
    seed=260927,
    feature_names=ALL_FEATURES,
)
print("fit seconds", time.time() - t0, "pred shape", pred.shape, "alpha", meta["alpha"], flush=True)

from v20y_model import export

out = Path(r"D:\AI+钢铁\releases\submission_candidates_20260928\_R20_OOF5_Iron_build")
if out.exists():
    raise SystemExit(f"existing output {out}")
identity = export(test.sample_id.astype(str).tolist(), pred, out)
report = {
    "candidate": "R20_OOF5_Iron",
    "status": "research_candidate_unscored",
    "split": "synthetic_round2_v2",
    "rows": len(test),
    "recipe": recipe,
    "seed": 260927,
    "alpha": meta["alpha"],
    "identity": identity,
    "official_score": None,
    "test_labels_used": False,
    "source": "afternoon_evening_structural_dream_20260927_r20_mechanisms",
    "local_dev_score": 96.289834871,
    "local_baseline_score": 96.286387043,
    "local_delta": 0.003447828,
    "warning": "Local OOF score only; official score unknown.",
}
(out / "R20_EXPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
meta_small = {
    k: v
    for k, v in meta.items()
    if k
    not in {
        "train_predictions",
        "baseline_predictions",
        "baseline_train_predictions",
        "oof_baseline",
        "oof_candidate",
        "candidate_predictions",
        "candidate_train_predictions",
    }
}
(out / "R20_FIT_METADATA.json").write_text(
    json.dumps(meta_small, ensure_ascii=False, indent=2, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)),
    encoding="utf-8",
)
final = Path(r"D:\AI+钢铁\releases\submission_candidates_20260928\求放过_R20_OOF5_Iron_322_submission.zip")
if final.exists():
    raise SystemExit(f"final exists {final}")
(out / "submission.zip").replace(final)
print("FINAL", final, flush=True)
print("IDENTITY", identity, flush=True)
print("sha", hashlib.sha256(final.read_bytes()).hexdigest(), flush=True)
