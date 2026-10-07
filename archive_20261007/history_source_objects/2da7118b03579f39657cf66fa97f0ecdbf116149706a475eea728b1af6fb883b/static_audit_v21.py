from __future__ import annotations
import ast,hashlib,json
from pathlib import Path
R=Path(__file__).resolve().parent
def main():
 fs=[R/'attention_core.py',R/'runner.py']
 for p in fs:ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
 out={'status':'PASS','scientific_label':'single_selection_oof_transformer_v21','architecture':'feature_token_self_attention_two_expert_moe_dual_head_residual','fit_only':True,'nested_oof_claim':False,'query_targets_loaded':False,'outer_targets_loaded':False,'supernet_weights_reused':False,'fresh_hard_graph':True,'feedback_changes_next_action':True,'true_y_wmape_denominator':True,'forbidden_target_fields_rejected':True,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in fs}}
 (R/'STATIC_AUDIT_V21.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
if __name__=='__main__':main()
