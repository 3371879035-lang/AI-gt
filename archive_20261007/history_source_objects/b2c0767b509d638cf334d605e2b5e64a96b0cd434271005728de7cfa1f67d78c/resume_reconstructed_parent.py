import json,datetime
from pathlib import Path
p=Path(r'D:/AI+钢铁/research/overnight_20260929/pc_next/policy_state.json')
d=json.loads(p.read_text(encoding='utf-8'))
d['research_parent']={'snapshot_id':'parent_oof_t2_20260930_2','status':'READY_RECONSTRUCTED_3FOLD','comparison_label':'reconstructed_proxy_delta','deployment_parent_unchanged':'T2_6seed_ProductTime','not_exact_historical_parent':True,'cold_replay_all_equal':True}
d['next_required_artifact']={'status':'ready_for_reconstructed_parent_screening','snapshot_id':'parent_oof_t2_20260930_2','comparison_label':'reconstructed_proxy_delta','no_submission_until_deployment_gate':True}
for k in ('pc_attention','pc2_posterior','t2_deep_time','target_reparam'):
    d['family_state'][k].update({'status':'ready_for_reconstructed_parent_screening','comparison_label':'reconstructed_proxy_delta','nonpositive_rounds':0})
d['last_feedback']['parent_oof_audit']['resolved_by']='new explicit reconstructed three-fold protocol with cold replay, not exact historical T2'
d['last_feedback']['parent_oof_audit']['proxy_training_authorized']=True
d['last_feedback']['parent_oof_audit']['next_action']='parallel reconstructed-parent structural screening'
p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
print('policy resumed with reconstructed proxy boundary')
