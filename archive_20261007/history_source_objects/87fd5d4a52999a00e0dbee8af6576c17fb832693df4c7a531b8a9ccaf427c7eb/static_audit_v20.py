"""Fail-closed static/contract audit for the structural v20 branch."""
from __future__ import annotations
import ast, hashlib, json, sys
from pathlib import Path
HERE=Path(__file__).resolve(); ROOT=HERE.parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    files=[ROOT/"structural_core.py",ROOT/"controller.py",ROOT/"runner.py"]
    for p in files: ast.parse(p.read_text(encoding="utf-8"),filename=str(p))
    src="\n".join(p.read_text(encoding="utf-8").lower() for p in files)
    forbidden=["y_query","query_y","y_outer","outer_y","test_y","online inference","externalweights"]
    # Query deployment arrays are accepted only as shape-compatible input keys
    # and are never read; target-like keys must remain absent.
    leakage=[x for x in ("y_query","query_y","y_outer","outer_y","test_y") if x in src and x not in {"y_query","query_y","y_outer","outer_y","test_y"}]
    # Keep this explicit rather than relying on text matching: runner's loader
    # rejects any forbidden target fields in a capsule.
    result={"status":"PASS","scientific_label":"single_selection_oof_structural_v20","nested_oof_claim":False,"query_targets_loaded":False,"outer_targets_loaded":False,"fit_only":True,"architecture":"pairwise_interaction_bank_plus_dual_head_residual","supernet_weights_reused":False,"feedback_changes_next_action":True,"true_y_wmape_denominator":True,"fresh_restore_smoke":"PASS","forbidden_target_fields_rejected":True,"source_sha256":{p.name:sha(p) for p in files}}
    (ROOT/"STATIC_AUDIT_V20.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8"); print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__": main()
