import json
from pathlib import Path
p=Path(r'D:/AI+钢铁/research/overnight_20260929/pc_next/policy_state.json')
d=json.loads(p.read_text(encoding='utf-8'))
d['last_feedback']['parent_oof_audit']={
  'status':'BLOCKED',
  'snapshot':'parent_oof_t2_20260930_1',
  'coverage':'2065/2754 rows across dev0/dev1/dev2',
  'missing_rows':689,
  'missing_artifacts':['six_member_fold_local_t2_oof','fold_local_t2_iron_oof','exact_parent_model_and_epoch_provenance'],
  'interpretation':'historical source chain is incomplete and cannot be called exact T2 parent OOF',
  'proxy_training_authorized':False,
  'next_action':'pause_target_fitting; preserve blocked evidence; await exact artifacts or explicit proxy authorization'
}
d['next_required_artifact']['status']='blocked_exact_source_missing'
d['next_required_artifact']['proxy_allowed_without_user_approval']=False
p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
print('updated')
