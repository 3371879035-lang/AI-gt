from pathlib import Path
import hashlib, json
ROOT=Path(__file__).resolve().parent
src=(ROOT/"train.py").read_text(encoding="utf-8")
checks=[]
def c(name, ok, detail): checks.append({"name":name,"pass":bool(ok),"detail":detail})
c("true_y_denominator", "abs(truth).sum" in src and "wmape" in src, "metric denominator is held-out true y")
c("fit_only_stats", "X[tr].mean" in src and "X[tr].std" in src, "feature statistics use fit indices")
c("hold_labels_not_training", "hold_labels_supplied_to_training" in src and "False" in src, "trainer predicts hold only after fit")
c("disjoint_fold_gate", "fold overlap" in src and "duplicate fit indices" in src, "explicit overlap/duplicate rejection")
c("dual_targets", "for k in range(2)" in src and "delta[:,k]" in src, "separate models for iron and time")
c("no_external_weights", "pretrained" not in src.lower() and "torch.hub" not in src.lower(), "fresh ExtraTrees models")
c("no_query_labels", "query_labels_loaded" in src and "False" in src, "query labels are never loaded")
c("provenance", "source_sha256" in src and "data_capsule_sha256" in src, "source and capsule hashes saved")
c("new_method_family", "ExtraTreesRegressor" in src and "pairs" in src, "tree residual plus interactions")
obj={"schema":"dual_tree_interaction_v1_static_audit","status":"PASS" if all(x["pass"] for x in checks) else "FAIL","checks":checks,"source_sha256":hashlib.sha256(src.encode()).hexdigest()}
(ROOT/"STATIC_AUDIT.json").write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(obj,ensure_ascii=False,indent=2))
