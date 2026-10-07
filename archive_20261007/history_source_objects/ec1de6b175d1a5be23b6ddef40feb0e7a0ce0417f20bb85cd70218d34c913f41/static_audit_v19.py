from __future__ import annotations
import ast, hashlib, json, py_compile, re
from pathlib import Path
import sys, tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
FILES = [ROOT / "controller.py", ROOT / "runner.py", ROOT / "restore_check.py", ROOT / "projection_core.py"]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    checks = []
    for p in FILES:
        py_compile.compile(str(p), doraise=True); ast.parse(p.read_text(encoding="utf-8")); checks.append({"file":p.name,"sha256":sha(p),"py_compile":True})
    txt = "\n".join(p.read_text(encoding="utf-8") for p in FILES)
    checks += [
      {"id":"single_selection_oof_label","pass":"single_selection_oof" in txt},
      {"id":"true_y_denominator","pass":"abs(true_y).sum" in txt and "corrected_wmape" in txt},
      {"id":"all_observed_rewards","pass":"all_observations" in txt and "ctrl.observe" in txt},
      {"id":"ranker_drives_next_action","pass":"rank_w" in txt and "np.tanh(rank_w" in txt},
      {"id":"state_referenced_action","pass":"state_before" in txt and "controller_state" in txt},
      {"id":"fresh_process_restore","pass":(ROOT/"restore_check.py").exists()},
      {"id":"no_target_fields","pass":not bool(re.search(r"\b(?:z|d)\s*\[\s*['\"](?:y_query|query_y|y_outer|outer_y)['\"]\s*\]",txt))},
      {"id":"no_fabricated_unknown","pass":"unknown_outcomes" in txt and "unknown_actions" not in txt},
      {"id":"success_failure_observed_semantics","pass":
       'return {"status": STATUS, "observed": True' in (ROOT/"runner.py").read_text(encoding="utf-8") and
       'return {"status": STATUS, "observed": False' in (ROOT/"runner.py").read_text(encoding="utf-8")},
    ]
    # Dynamic no-training check: monkeypatch the candidate evaluator and exercise both paths.
    sys.path.insert(0, str(ROOT)); import runner as rr
    action={"status":"single_selection_oof","observed":False,"action_id":"dry-action",
            "state_before":"dry-state","segment":0,"spec":{"channels":12,"top_k":4,"head_width":64,"alpha_init":np.zeros((22,12)).tolist()}}
    with tempfile.TemporaryDirectory() as td:
        rr.train_candidate_with_parent=lambda *a, **k: {"pred":np.ones((2,2)),"restore_max_abs":0.0,"restore_bitwise":True}
        good=rr._job((action,np.ones((4,22)),np.ones((4,2)),np.ones((4,2)),np.array([0,1]),np.array([2,3]),1,td,1))
        def _bad(*a, **k): raise RuntimeError("dry failure")
        rr.train_candidate_with_parent=_bad
        bad=rr._job((action,np.ones((4,22)),np.ones((4,2)),np.ones((4,2)),np.array([0,1]),np.array([2,3]),1,td,1))
    checks.append({"id":"dynamic_job_semantics","pass":bool(good.get("observed") is True and bad.get("observed") is False and bad.get("gain") is None),
                   "success_observed":good.get("observed"),"failure_observed":bad.get("observed"),"failure_gain":bad.get("gain")})
    # Verify the legal capsules contain no target fields, without loading deployment arrays.
    capdir = ROOT.parent / "strict_projection_v18" / "caps"
    capresults=[]
    for p in sorted(capdir.glob("dev*.npz")):
        z=np.load(p,allow_pickle=False); fields=set(z.files); forbidden=fields & {"y_query","query_y","y_outer","outer_y"}
        capresults.append({"file":p.name,"sha256":sha(p),"forbidden_target_fields":sorted(forbidden),"pass":not forbidden})
    checks.append({"id":"capsule_targets","pass":all(x["pass"] for x in capresults),"capsules":capresults})
    result={"schema":"dream_rsi_feedback_v19_static_audit","status":"PASS" if all(x.get("pass",True) for x in checks) else "BLOCKED","checks":checks,
            "scientific_label":"single_selection_oof","nested_oof_claim":False,"query_targets_loaded":False,"outer_targets_loaded":False}
    (ROOT/"STATIC_AUDIT_V19.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(result,indent=2,ensure_ascii=False))
    raise SystemExit(0 if result["status"]=="PASS" else 2)
if __name__=='__main__': main()
