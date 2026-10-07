import json,hashlib,datetime
from pathlib import Path
root=Path(r'D:/AI+钢铁/research/overnight_20260929/pc_next')
policy_path=root/'policy_state.json'
policy=json.loads(policy_path.read_text(encoding='utf-8'))
policy['last_feedback']={
  'batch':'batch_000_PC_A_and_PC2_plus_structural_islands',
  'observed_at':'2026-09-30T00:30:00+08:00',
  'comparison':'local_parent_exact_delta_only',
  'results':{
    'pc_attention':'blocked_before_training',
    'pc2_posterior':'blocked_missing_parent_oof',
    't2_deep_time':'blocked_before_training',
    'target_reparam':'blocked_missing_parent_oof',
    'event_mapping':'blocked_current_split_no_legal_mapping'
  },
  'metrics':None,
  'interpretation':'protocol_blocked_before_fit; no candidate score or gain inferred',
  'replay_action':'freeze_fold_local_parent_oof_and_recipe_before_any_target_fit',
  'unknown_scores_remain_null':True
}
for fam in ['pc_attention','pc2_posterior','state_space','t2_deep_time','target_reparam']:
    policy.setdefault('family_state',{}).setdefault(fam,{'status':'unrun','nonpositive_rounds':0})
    if fam=='state_space':
        policy['family_state'][fam].update({'status':'audit_blocked','last_reason':'synthetic_round2_v2_has_no_legal_event_time_mapping'})
    elif fam in ('pc_attention','pc2_posterior','t2_deep_time','target_reparam'):
        policy['family_state'][fam].update({'status':'protocol_blocked','last_reason':'immutable_snapshot_missing_fold_local_parent_oof','nonpositive_rounds':0})
policy['next_required_artifact']={
  'artifact':'fold_local_t2_parent_oof_snapshot',
  'rows':2754,
  'required_fields':['sample_id','fold_id','time_parent_oof','expert_oof_sources','mdv2_oof_source','recipe_hash','source_hashes'],
  'gate':'reject if mixed source or shared mutable pool',
  'then_parallel':['pc_attention','pc2_posterior','t2_deep_time','target_reparam']
}
policy_path.write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf-8')
summary={
  'batch':'batch_000_PC_A_and_PC2_plus_structural_islands',
  'snapshot':'parent_t2_20260929_1',
  'comparison':'local_parent_exact_delta_only',
  'completed':{
    'pc_attention':json.loads((root/'pc_attention/attention_pc_feedback.json').read_text(encoding='utf-8')),
    'pc2':json.loads((root/'pc2_no_attention/pc2_feedback.json').read_text(encoding='utf-8')),
    't2_deep_time':json.loads((root/'t2_deep_time/t2_deep_time_feedback.json').read_text(encoding='utf-8')),
    'target_reparam':json.loads((root/'target_reparam/target_reparam_feedback.json').read_text(encoding='utf-8')),
  },
  'event_audit':json.loads((root.parent/'event_mapping_audit.json').read_text(encoding='utf-8')) if (root.parent/'event_mapping_audit.json').exists() else {'status':'not_found'},
  'result':'all_target_fits_blocked_before_training',
  'no_fabricated_metrics':True,
  'next':'freeze fold-local parent OOF and recipe manifest'
}
(root/'batch_000_feedback_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'policy_updated':str(policy_path),'summary':str(root/'batch_000_feedback_summary.json'),'next':policy['next_required_artifact']},ensure_ascii=False))
